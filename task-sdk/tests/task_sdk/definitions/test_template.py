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

import datetime
from dataclasses import dataclass
from typing import Any

import jinja2
import pytest

from airflow.sdk import DAG, BaseNotifier, BaseOperator, FileTemplate, StringTemplate, Template, converters
from airflow.sdk.definitions._internal.templater import Templater
from airflow.sdk.definitions.template import literal


def test_not_render_literal_value():
    templater = Templater()
    templater.template_ext = []
    context = {}
    content = literal("Hello {{ name }}")

    rendered_content = templater.render_template(content, context)

    assert rendered_content == "Hello {{ name }}"


def test_not_render_file_literal_value():
    templater = Templater()
    templater.template_ext = [".txt"]
    context = {}
    content = literal("template_file.txt")

    rendered_content = templater.render_template(content, context)

    assert rendered_content == "template_file.txt"


class TemplatedOperator(BaseOperator):
    template_fields = ("value", "values")

    def __init__(self, *, value: Any = None, values: Any = None, other: Any = None, **kwargs):
        super().__init__(**kwargs)
        self.value = value
        self.values = values
        self.other = other


def _render(op: BaseOperator, dag: DAG | None = None, **context: Any) -> None:
    context.setdefault("ds", "2026-12-05")
    if dag is not None:
        context["dag"] = dag
    op.render_template_fields(context)  # type: ignore[arg-type]


class TestConverters:
    @pytest.mark.parametrize(
        ("converter", "value", "expected"),
        [
            (converters.json, '{"a": [1, 2]}', {"a": [1, 2]}),
            (converters.literal_eval, "[1, 'x', None]", [1, "x", None]),
            (converters.date, "2026-12-05", datetime.date(2026, 12, 5)),
            (
                converters.datetime,
                "2026-12-05T01:02:03+00:00",
                datetime.datetime(2026, 12, 5, 1, 2, 3, tzinfo=datetime.UTC),
            ),
            (converters.int, "42", 42),
            (converters.float, "1.5", 1.5),
            (converters.bool, "True", True),
            (converters.bool, " no ", False),
            (converters.bool, "0", False),
        ],
    )
    def test_convert(self, converter, value, expected):
        assert converter(value) == expected

    def test_bool_rejects_unknown_strings(self):
        with pytest.raises(ValueError, match="Cannot convert 'maybe' to bool"):
            converters.bool("maybe")

    def test_names_are_stable(self):
        assert StringTemplate("x", converter=converters.date).describe()["converter"] == (
            "airflow.sdk.converters.date"
        )


class TestStringTemplate:
    def test_renders_with_converter(self):
        with DAG("d", schedule=None, params={"n": 5}) as dag:
            op = TemplatedOperator(
                task_id="t",
                value={
                    "plain": StringTemplate("{{ ds }}"),
                    "day": StringTemplate("{{ ds }}", converter=converters.date),
                    "limits": StringTemplate('{"max": {{ params.n }}}', converter=converters.json),
                },
            )
        _render(op, dag, params={"n": 5})
        assert op.value == {
            "plain": "2026-12-05",
            "day": datetime.date(2026, 12, 5),
            "limits": {"max": 5},
        }

    def test_nested_in_containers(self):
        with DAG("d", schedule=None) as dag:
            op = TemplatedOperator(
                task_id="t",
                value=[
                    StringTemplate("{{ ds }}"),
                    (StringTemplate("{{ 1 + 1 }}", converter=converters.int),),
                ],
                values={"k": {StringTemplate("{{ ds }}")}},
            )
        _render(op, dag)
        assert op.value == ["2026-12-05", (2,)]
        assert op.values == {"k": {"2026-12-05"}}

    def test_user_macros_and_filters(self):
        with DAG(
            "d",
            schedule=None,
            user_defined_macros={"greet": lambda: "hi"},
            user_defined_filters={"shout": str.upper},
        ) as dag:
            op = TemplatedOperator(
                task_id="t", value=StringTemplate("{{ greet() | shout }} {{ day | ds_nodash }}")
            )
        _render(op, dag, day=datetime.date(2026, 12, 5))
        assert op.value == "HI 20261205"

    def test_without_dag(self):
        assert Templater().render_template(StringTemplate("{{ x }}"), {"x": 1}) == "1"
        assert StringTemplate("{{ x }}", converter=converters.int).resolve({"x": 1}) == 1  # type: ignore[arg-type]

    def test_converter_must_be_callable(self):
        with pytest.raises(TypeError, match="converter must be callable"):
            StringTemplate("x", converter="date")  # type: ignore[arg-type]

    def test_source_must_be_str(self):
        with pytest.raises(TypeError, match="source must be a str"):
            StringTemplate(1)  # type: ignore[arg-type]

    def test_repr_has_no_address(self):
        template = StringTemplate("{{ ds }}", converter=lambda s: s)
        assert "0x" not in repr(template)
        assert repr(template) == (
            "StringTemplate(source='{{ ds }}', converter='"
            f"{__name__}.TestStringTemplate.test_repr_has_no_address.<locals>.<lambda>')"
        )

    def test_hashable_and_equal_by_value(self):
        assert StringTemplate("a") == StringTemplate("a")
        assert len({StringTemplate("a"), StringTemplate("a"), FileTemplate("a")}) == 2

    def test_no_xcom_references(self):
        with DAG("d", schedule=None):
            upstream = TemplatedOperator(task_id="u")
            op = TemplatedOperator(task_id="t", value=StringTemplate("{{ ti.xcom_pull('u') }}"))
        assert op.upstream_task_ids == set()
        assert upstream.downstream_task_ids == set()


class TestNativeRendering:
    """Templates render to a string and ignore ``render_template_as_native_obj``."""

    @pytest.mark.parametrize(
        ("dag_native", "op_native"),
        [
            pytest.param(True, None, id="dag-on"),
            pytest.param(False, True, id="op-on"),
            pytest.param(True, False, id="dag-on-op-off"),
            pytest.param(True, True, id="both-on"),
        ],
    )
    def test_native_flags_do_not_apply(self, dag_native, op_native):
        with DAG("d", schedule=None, render_template_as_native_obj=dag_native) as dag:
            op = TemplatedOperator(
                task_id="t",
                value=StringTemplate("{{ 1 + 1 }}"),
                values="{{ 1 + 1 }}",
                render_template_as_native_obj=op_native,
            )
        _render(op, dag)
        assert op.value == "2"
        assert op.values == (2 if op._should_render_native(dag) else "2")

    def test_native_operator_without_dag(self):
        op = TemplatedOperator(
            task_id="t",
            value=StringTemplate("{{ 1 + 1 }}"),
            render_template_as_native_obj=True,
        )
        _render(op)
        assert op.value == "2"

    def test_native_dag_keeps_macros_and_sandbox(self):
        with DAG(
            "d", schedule=None, render_template_as_native_obj=True, user_defined_macros={"two": lambda: 2}
        ) as dag:
            op = TemplatedOperator(task_id="t", value=StringTemplate("{{ two() + 1 }}"))
            unsafe = TemplatedOperator(task_id="u", value=StringTemplate("{{ ''.__class__.__mro__ }}"))
        _render(op, dag)
        assert op.value == "3"
        with pytest.raises(jinja2.exceptions.SecurityError):
            _render(unsafe, dag)

    def test_notifier(self):
        class Notifier(BaseNotifier):
            template_fields = ("message",)

            def __init__(self, message):
                super().__init__()
                self.message = message

            def notify(self, context):
                pass

        with DAG("d", schedule=None, render_template_as_native_obj=True) as dag:
            pass
        notifier = Notifier(message=StringTemplate("{{ 1 + 1 }}"))
        notifier.render_template_fields({"dag": dag})  # type: ignore[arg-type]
        assert notifier.message == "2"


class TestFileTemplate:
    @pytest.fixture
    def dag_folder(self, tmp_path):
        (tmp_path / "sql").mkdir()
        (tmp_path / "sql" / "report.sql").write_text("select {{ params.n }} -- {{ ds }}")
        (tmp_path / "data.json").write_text('{"day": "{{ ds }}"}')
        return tmp_path

    def test_loads_relative_to_dag_folder(self, dag_folder):
        with DAG("d", schedule=None) as dag:
            op = TemplatedOperator(task_id="t", value=FileTemplate("sql/report.sql"))
        dag.fileloc = str(dag_folder / "dag.py")
        _render(op, dag, params={"n": 3})
        assert op.value == "select 3 -- 2026-12-05"

    def test_loads_from_template_searchpath(self, dag_folder, tmp_path_factory):
        with DAG("d", schedule=None, template_searchpath=[str(dag_folder)]) as dag:
            op = TemplatedOperator(task_id="t", value=FileTemplate("data.json", converter=converters.json))
        dag.fileloc = str(tmp_path_factory.mktemp("elsewhere") / "dag.py")
        _render(op, dag)
        assert op.value == {"day": "2026-12-05"}

    def test_suffix_does_not_matter(self, dag_folder):
        """No template_ext is needed: any file renders, and a matching suffix in a plain string still loads."""
        (dag_folder / "notes.txt").write_text("{{ ds }}")
        with DAG("d", schedule=None, template_searchpath=[str(dag_folder)]) as dag:
            op = TemplatedOperator(task_id="t", value=FileTemplate("notes.txt"))
        _render(op, dag)
        assert op.value == "2026-12-05"

    def test_own_searchpath(self, dag_folder):
        with DAG("d", schedule=None) as dag:
            op = TemplatedOperator(
                task_id="t", value=FileTemplate("report.sql", searchpath=[str(dag_folder / "sql")])
            )
        _render(op, dag, params={"n": 1})
        assert op.value == "select 1 -- 2026-12-05"
        assert FileTemplate("x", searchpath=str(dag_folder)).searchpath == (str(dag_folder),)
        assert FileTemplate("x", searchpath=dag_folder).searchpath == (str(dag_folder),)
        assert FileTemplate(dag_folder / "x").path == str(dag_folder / "x")

    def test_own_searchpath_without_dag(self, dag_folder):
        template = FileTemplate("data.json", searchpath=[str(dag_folder)], converter=converters.json)
        assert Templater().render_template(template, {"ds": "x"}) == {"day": "x"}

    def test_missing_file(self, dag_folder):
        with DAG("d", schedule=None, template_searchpath=[str(dag_folder)]) as dag:
            op = TemplatedOperator(task_id="t", value=FileTemplate("missing.sql"))
        with pytest.raises(jinja2.TemplateNotFound, match="missing.sql"):
            _render(op, dag)

    def test_no_loader_without_dag(self):
        with pytest.raises(jinja2.TemplateNotFound, match="no Dag and no searchpath"):
            Templater().render_template(FileTemplate("a.sql"), {})

    def test_describe(self):
        assert FileTemplate("a.sql", searchpath=["/x"], converter=converters.json).describe() == {
            "__template__": "file",
            "path": "a.sql",
            "searchpath": ["/x"],
            "converter": "airflow.sdk.converters.json",
        }


class TestCustomTemplate:
    def test_subclass(self):
        @dataclass(frozen=True, repr=False)
        class Upper(Template):
            source: str

            def render(self, context, jinja_env):
                return self._convert(jinja_env.from_string(self.source).render(**context).upper())

        with DAG("d", schedule=None) as dag:
            op = TemplatedOperator(task_id="t", value=Upper("day {{ ds }}"))
        _render(op, dag)
        assert op.value == "DAY 2026-12-05"
        assert Upper("x").describe() == {
            "__template__": f"{__name__}.{Upper.__qualname__}",
            "source": "x",
            "converter": None,
        }
        assert repr(Upper("a")) != repr(Upper("b"))

    def test_template_is_abstract(self):
        with pytest.raises(TypeError):
            Template()  # type: ignore[abstract]


class TestMisplacedTemplate:
    """A Template outside template_fields is a parse-time error."""

    def test_init(self):
        with pytest.raises(ValueError, match=r"TemplatedOperator 't': attribute 'other' holds a Template"):
            TemplatedOperator(task_id="t", other=StringTemplate("{{ ds }}"))

    def test_nested(self):
        with pytest.raises(ValueError, match="'other' holds a Template"):
            TemplatedOperator(task_id="t", other={"a": [(StringTemplate("{{ ds }}"),)]})

    def test_message_lists_template_fields(self):
        with pytest.raises(ValueError, match="Templated fields: value, values$"):
            TemplatedOperator(task_id="t", other=StringTemplate("x"))

    def test_assignment_after_init(self):
        op = TemplatedOperator(task_id="t")
        with pytest.raises(ValueError, match="'other' holds a Template"):
            op.other = StringTemplate("{{ ds }}")
        op.value = StringTemplate("{{ ds }}")  # a template field is fine

    def test_default_args(self):
        with DAG("d", schedule=None, default_args={"other": StringTemplate("x")}):
            with pytest.raises(ValueError, match="'other' holds a Template.*It comes from default_args"):
                TemplatedOperator(task_id="t")

    def test_default_args_for_template_field_is_fine(self):
        with DAG("d", schedule=None, default_args={"value": StringTemplate("{{ ds }}")}) as dag:
            op = TemplatedOperator(task_id="t")
        _render(op, dag)
        assert op.value == "2026-12-05"

    def test_no_false_positive_from_internals(self):
        """The operator's record of its init kwargs, its Dag and other tasks are never walked."""
        with DAG("d", schedule=None) as dag:
            first = TemplatedOperator(task_id="a", value=StringTemplate("{{ ds }}"))
            second = TemplatedOperator(task_id="b", values=[StringTemplate("{{ ds }}")])
            first >> second
        assert first._BaseOperator__init_kwargs["value"] == StringTemplate("{{ ds }}")  # type: ignore[attr-defined]
        assert dag.task_dict == {"a": first, "b": second}

    def test_partial(self):
        with DAG("d", schedule=None):
            with pytest.raises(
                ValueError, match=r"TemplatedOperator.partial\(\) for task 't': argument 'other'"
            ):
                TemplatedOperator.partial(task_id="t", other=StringTemplate("x"))

    def test_partial_default_args(self):
        with DAG("d", schedule=None, default_args={"other": StringTemplate("x")}):
            with pytest.raises(ValueError, match="argument 'other'.*It comes from default_args"):
                TemplatedOperator.partial(task_id="t")

    @pytest.mark.filterwarnings("ignore:Task 't' was never mapped")
    def test_expand(self):
        with DAG("d", schedule=None):
            with pytest.raises(
                ValueError, match=r"TemplatedOperator.expand\(\) for task 't': argument 'other'"
            ):
                TemplatedOperator.partial(task_id="t").expand(other=[StringTemplate("x")])

    @pytest.mark.filterwarnings("ignore:Task 't' was never mapped")
    def test_expand_kwargs(self):
        with DAG("d", schedule=None):
            with pytest.raises(ValueError, match=r"expand_kwargs\(\) for task 't': argument 'other'"):
                TemplatedOperator.partial(task_id="t").expand_kwargs([{"other": StringTemplate("x")}])

    def test_mapped_private_template_field(self):
        """An argument ``x`` stored as template field ``_x`` is templated."""

        class PrivateFieldOperator(BaseOperator):
            template_fields = ("_path",)

            def __init__(self, *, path=None, **kwargs):
                super().__init__(**kwargs)
                self._path = path

        with DAG("d", schedule=None):
            PrivateFieldOperator(task_id="t", path=StringTemplate("{{ ds }}"))
            PrivateFieldOperator.partial(task_id="u", path=StringTemplate("{{ ds }}")).expand(
                task_display_name=["a"]
            )

    def test_mapped_template_fields_are_fine(self):
        with DAG("d", schedule=None):
            TemplatedOperator.partial(task_id="t", values=StringTemplate("x")).expand(
                value=[StringTemplate("{{ ds }}"), "b"]
            )
            TemplatedOperator.partial(task_id="u").expand_kwargs([{"value": StringTemplate("x")}])


class TestStrIsRejected:
    def test_str_raises(self):
        with pytest.raises(TypeError, match="can't be used as a string before"):
            str(StringTemplate("{{ ds }}"))
        with pytest.raises(TypeError, match="can't be used as a string before"):
            f"{FileTemplate('a.sql')}"

    def test_operator_converting_with_str_fails_at_parse(self):
        class StrOperator(BaseOperator):
            template_fields = ("value",)

            def __init__(self, *, value, **kwargs):
                super().__init__(**kwargs)
                self.value = str(value)

        with pytest.raises(TypeError, match="can't be used as a string before"):
            StrOperator(task_id="t", value=StringTemplate("{{ params.x }}"))


class TestStartFromTrigger:
    def test_template_in_trigger_kwargs_is_rejected(self):
        from airflow.triggers.base import StartTriggerArgs

        class TriggerOperator(BaseOperator):
            template_fields = ("moment",)
            start_from_trigger = True

            def __init__(self, *, moment, **kwargs):
                super().__init__(**kwargs)
                self.moment = moment
                self.start_trigger_args = StartTriggerArgs(
                    trigger_cls="x.Trigger", next_method="execute", trigger_kwargs={"moment": moment}
                )

        with pytest.raises(ValueError, match=r"Template in start_trigger_args \('moment'\)"):
            TriggerOperator(task_id="t", moment=StringTemplate("{{ ds }}"))
        TriggerOperator(task_id="u", moment="{{ ds }}")
