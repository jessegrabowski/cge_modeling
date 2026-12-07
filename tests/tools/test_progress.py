import io
import re

from rich.console import Console

from cge_modeling.tools.progress import ROOT_STATISTICS, simulation_progress


def render_table(progress) -> str:
    console = Console(file=io.StringIO(), width=160, record=True)
    console.print(progress.make_tasks_table(progress.tasks))
    return console.export_text()


def test_simulation_progress_resets_the_row_of_a_stage_that_runs_again():
    progress = simulation_progress(ROOT_STATISTICS)
    first = progress.add_task("Finding Roots", total=10, f_value=0.5)
    progress.update(first, completed=10)
    second = progress.add_task("Finding Roots", total=4, f_value=0.25)

    _, _, row = [line for line in render_table(progress).splitlines() if line.strip()]

    assert second == first
    assert len(progress.tasks) == 1
    assert row.rstrip().endswith(" 0/4")
    assert re.findall(r"\d+\.\d{8}", row) == ["0.25000000"]


def test_disabled_simulation_progress_adds_no_tasks():
    progress = simulation_progress(ROOT_STATISTICS, enabled=False)

    with progress:
        task = progress.add_task("Path (rk4)", total=10, f_value=1.0)

    assert task is None
