# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.
from __future__ import annotations

import abc
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from airflow.sdk.definitions._internal.mixins import ResolveMixin
from airflow.sdk.definitions._internal.templater import LiteralValue

if TYPE_CHECKING:
    import jinja2

    from airflow.sdk.definitions.context import Context
    from airflow.sdk.types import Operator

__all__ = ["FileTemplate", "StringTemplate", "Template", "literal"]


def literal(value: Any) -> LiteralValue:
    """
    Wrap a value to ensure it is rendered as-is without applying Jinja templating to its contents.

    Designed for use in an operator's template field.

    :param value: The value to be rendered without templating
    """
    return LiteralValue(value)


def _converter_name(converter: Callable[[str], Any] | None) -> str | None:
    """
    Name a converter stably, by module and qualified name.

    Never uses ``repr()``: a function's repr holds its memory address, which would change the
    serialized Dag, and so its hash, on every parse.
    """
    if converter is None:
        return None
    target = converter if hasattr(converter, "__qualname__") else type(converter)
    module = getattr(target, "__module__", None)
    name = getattr(target, "__qualname__", None) or type(converter).__qualname__
    return f"{module}.{name}" if module else name


@dataclass(frozen=True, repr=False)
class Template(ResolveMixin, abc.ABC):
    """
    A value that is rendered with Jinja when the task runs.

    Put a template in a field listed in the operator's ``template_fields``. It is rendered on the
    worker, right before ``execute``, and the result then goes through ``converter`` if one is
    given. Rendering always produces a string first; to get another type, pass a converter, such as
    one from :mod:`airflow.sdk.converters`. ``render_template_as_native_obj`` does not apply to
    templates.

    Subclass it to add another kind of template: implement :meth:`render`, and override
    :meth:`describe` to show what it renders.
    """

    converter: Callable[[str], Any] | None = field(default=None, kw_only=True)

    @abc.abstractmethod
    def render(self, context: Context, jinja_env: jinja2.Environment) -> Any:
        """
        Render this template and apply its converter.

        :param context: The task's template context.
        :param jinja_env: The Jinja environment to render with. Airflow passes the task's
            sandboxed, non-native environment, so user-defined macros and filters work.
        """

    def describe(self) -> dict[str, Any]:
        """
        Return a JSON-safe description of this template.

        Dag serialization stores this for display (the UI's template-field view and the serialized
        Dag hash), so it must be stable across parses: no memory addresses, no unordered content.
        Subclasses should override it to include what they render.
        """
        cls = type(self)
        return {
            "__template__": f"{cls.__module__}.{cls.__qualname__}",
            "converter": _converter_name(self.converter),
        }

    def _convert(self, rendered: str) -> Any:
        if self.converter is None:
            return rendered
        return self.converter(rendered)

    def iter_references(self) -> Iterable[tuple[Operator, str]]:
        """
        Templates hold no XCom references.

        ``{{ ti.xcom_pull(...) }}`` inside a template adds no upstream dependency, the same as in a
        plain templated string.

        :meta private:
        """
        return ()

    def resolve(self, context: Context) -> Any:
        """
        Render with the Dag's sandboxed Jinja environment, or a default one when there is no Dag.

        Operators render templates through :meth:`render` with the task's environment. This is the
        fallback for code paths that only know the generic ``resolve`` protocol.

        :meta private:
        """
        from airflow.sdk.definitions._internal.templater import create_template_env

        dag = context.get("dag")
        env = dag.get_template_env(force_sandboxed=True) if dag else create_template_env()
        return self.render(context, env)

    def __repr__(self) -> str:
        args = ", ".join(f"{k}={v!r}" for k, v in self.describe().items() if k != "__template__")
        return f"{type(self).__name__}({args})"

    def __str__(self) -> str:
        # An operator that calls str() on its argument would otherwise keep the repr, Jinja
        # included, and render it "successfully" to the wrong value. Fail loudly instead.
        raise TypeError(
            f"{self!r} is only rendered in an operator's template fields and can't be used as a "
            "string before that. If an operator converts this argument with str(), pass a plain "
            "templated string instead."
        )


@dataclass(frozen=True, repr=False)
class StringTemplate(Template):
    """
    A Jinja template given as a string.

    .. code-block:: python

        BashOperator(task_id="t", bash_command=StringTemplate("echo {{ ds }}"))
        PythonOperator(
            task_id="p",
            python_callable=f,
            op_kwargs={"day": StringTemplate("{{ ds }}", converter=converters.date)},
        )

    :param source: The template source.
    :param converter: A callable applied to the rendered string, such as one from
        :mod:`airflow.sdk.converters`. Without one, the result is a string.
    """

    source: str

    def __post_init__(self) -> None:
        if not isinstance(self.source, str):
            raise TypeError(f"StringTemplate source must be a str, not {type(self.source).__name__}")

    def render(self, context: Context, jinja_env: jinja2.Environment) -> Any:
        from airflow.sdk.definitions.context import render_template_to_string

        template = jinja_env.from_string(self.source)
        return self._convert(render_template_to_string(template, context))

    def describe(self) -> dict[str, Any]:
        return {
            "__template__": "string",
            "source": self.source,
            "converter": _converter_name(self.converter),
        }


@dataclass(frozen=True, repr=False)
class FileTemplate(Template):
    """
    A Jinja template loaded from a file when the task runs.

    The path is looked up through the task's Jinja loader: relative to the Dag file's folder, then
    the Dag's ``template_searchpath``. Pass ``searchpath`` to look in these folders instead. Unlike a
    string ending in a ``template_ext`` suffix, the file suffix does not matter.

    .. code-block:: python

        SQLExecuteQueryOperator(task_id="q", sql=FileTemplate("queries/daily.sql"))

    :param path: Path of the template file, relative to the search path.
    :param converter: A callable applied to the rendered string, such as one from
        :mod:`airflow.sdk.converters`. Without one, the result is a string.
    :param searchpath: Folders to load the file from, instead of the Dag's search path.
    """

    path: str
    searchpath: Sequence[str] | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.path, str):
            raise TypeError(f"FileTemplate path must be a str, not {type(self.path).__name__}")
        if self.searchpath is not None:
            searchpath = (self.searchpath,) if isinstance(self.searchpath, str) else self.searchpath
            # Frozen dataclass: normalize to a tuple so the template stays hashable.
            object.__setattr__(self, "searchpath", tuple(str(p) for p in searchpath))

    def _get_env(self, jinja_env: jinja2.Environment) -> jinja2.Environment:
        if self.searchpath is None:
            return jinja_env
        import jinja2

        return jinja_env.overlay(loader=jinja2.FileSystemLoader(list(self.searchpath)))

    def render(self, context: Context, jinja_env: jinja2.Environment) -> Any:
        import jinja2

        from airflow.sdk.definitions.context import render_template_to_string

        env = self._get_env(jinja_env)
        if env.loader is None:
            raise jinja2.TemplateNotFound(
                self.path,
                message=f"Cannot load template file {self.path!r}: no Dag and no searchpath to load it from",
            )
        template = env.get_template(self.path)
        return self._convert(render_template_to_string(template, context))

    def describe(self) -> dict[str, Any]:
        return {
            "__template__": "file",
            "path": self.path,
            "searchpath": list(self.searchpath) if self.searchpath is not None else None,
            "converter": _converter_name(self.converter),
        }


def iter_templates(value: Any) -> Iterator[Template]:
    """
    Yield every :class:`Template` in *value*, looking inside plain containers only.

    Only ``dict`` (keys and values), ``list``, ``tuple``, ``set`` and ``frozenset`` are walked;
    other objects are never entered, so the walk can't reach an operator's Dag or other tasks.

    :meta private:
    """
    stack = [value]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        if isinstance(item, Template):
            yield item
        elif isinstance(item, (dict, list, tuple, set, frozenset)):
            if id(item) in seen:
                continue
            seen.add(id(item))
            if isinstance(item, dict):
                stack.extend(item.keys())
                stack.extend(item.values())
            else:
                stack.extend(item)


def find_misplaced_template(
    items: Iterable[tuple[str, Any]], template_fields: Iterable[str]
) -> tuple[str, Template] | None:
    """
    Return the first ``(name, template)`` whose name is not a template field, or None.

    Private names (a leading underscore) are skipped: they hold internal copies, such as the
    operator's own record of its ``__init__`` arguments.

    :meta private:
    """
    templated = set(template_fields)
    for name, value in items:
        if name.startswith("_") or name in templated:
            continue
        for template in iter_templates(value):
            return name, template
    return None


def misplaced_template_error(
    *,
    owner: str,
    name: str,
    template_fields: Iterable[str],
    kind: str = "attribute",
    from_default_args: bool = False,
) -> ValueError:
    """
    Build the parse-time error for a Template outside an operator's ``template_fields``.

    :meta private:
    """
    fields = ", ".join(sorted(template_fields)) or "(none)"
    source = " It comes from default_args." if from_default_args else ""
    return ValueError(
        f"{owner}: {kind} {name!r} holds a Template, but it is not a templated field, so the Template "
        f"would never be rendered.{source} Templated fields: {fields}"
    )
