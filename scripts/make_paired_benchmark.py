"""Create the agreed 160-run ACT/SmolVLA evaluation workbook."""

from pathlib import Path

from openpyxl import Workbook, load_workbook
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.worksheet.table import Table, TableStyleInfo
from openpyxl.workbook.properties import CalcProperties


OUT = Path(__file__).resolve().parents[1] / "ACT_SmolVLA_160_trial_benchmark.xlsx"
CONDITIONS = [
    ("Fixed bowl - fixed cube", "Fixed bowl, fixed cube"),
    ("Fixed bowl - varied cube", "Fixed bowl, random cube position"),
    ("Varied bowl - fixed cube", "Random bowl position, fixed cube"),
    ("Varied bowl - varied cube", "Random bowl position, random cube position"),
]
NAVY, TEAL, BLUE = "17324D", "007F82", "EAF3FB"
FAILURES = ["no-grasp", "grasped-dropped", "wrong-placement", "safety-stop / other"]


def outcome_formula(row):
    """Only coherent, fully scored runs enter denominators."""
    d, e, f, g, attempts = [f"{col}{row}" for col in "DEFGI"]
    return (
        f'=IF(COUNTA({d}:{g},{attempts})=0,"",'
        f'IF({f}="invalid-run",IF({g}="","CHECK","Invalid"),'
        f'IF(NOT(ISNUMBER({attempts})),"CHECK",'
        f'IF(OR({attempts}<0,{attempts}<>INT({attempts}),AND({d}="Y",{attempts}<1)),"CHECK",'
        f'IF(OR({d}="",{e}=""),"CHECK",'
        f'IF(AND({d}="Y",{e}="Y",OR({f}="",{f}="None")),"Success",'
        f'IF(AND({e}="N",OR({d}="Y",{d}="N"),'
        f'OR(AND({d}="N",{f}="no-grasp"),'
        f'AND({d}="Y",OR({f}="grasped-dropped",{f}="wrong-placement")),'
        f'AND({f}="safety-stop / other",{g}<>""))),"Failure","CHECK")))))))'
    )


def decorate(ws, widths):
    ws.sheet_view.showGridLines = False
    for col, width in widths.items():
        ws.column_dimensions[col].width = width
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_A4
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = 0
    for row in ws:
        for c in row:
            c.alignment = Alignment(vertical="center", wrap_text=True)
    ws.sheet_properties.outlinePr.summaryRight = False


def title(ws, text, last):
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=last)
    ws.cell(1, 1, text).font = Font(size=17, bold=True, color=NAVY)
    ws.row_dimensions[1].height = 32


def header(ws, row):
    for c in ws[row]:
        c.fill = PatternFill("solid", fgColor=NAVY)
        c.font = Font(bold=True, color="FFFFFF")
    ws.row_dimensions[row].height = 34


def create(reset_scores=False):
    if OUT.exists() and not reset_scores:
        raise FileExistsError(f"Refusing to overwrite {OUT}")
    wb = Workbook()
    summary = wb.active
    summary.title = "Summary"
    instructions = wb.create_sheet("Instructions")
    wb.calculation = CalcProperties(calcId=191029, fullCalcOnLoad=True)
    for index, (name, description) in enumerate(CONDITIONS, 1):
        ws = wb.create_sheet(name)
        title(ws, description, 9)
        ws.merge_cells("A2:I2")
        ws["A2"] = "20 paired layouts | 40 runs | restore position AND cube rotation before the second model"
        ws.append([])
        ws.append(["Run", "Layout", "Model", "Grasped? (Y/N)", "Placed? (Y/N)", "Failure mode", "Notes / invalid-run reason", "Scoring check", "Grasp attempts"])
        for layout in range(1, 21):
            models = ("ACT", "SmolVLA") if layout % 2 else ("SmolVLA", "ACT")
            for model in models:
                r = ws.max_row + 1
                ws.append([(layout - 1) * 2 + models.index(model) + 1, f"C{index}-{layout:02}", model, None, None, None, None, outcome_formula(r), None])
                ws.row_dimensions[r].height = 29
                for col in range(4, 8):
                    ws.cell(r, col).fill = PatternFill("solid", fgColor=BLUE)
                ws.cell(r, 8).font = Font(color="777777", size=10)
                ws.cell(r, 9).fill = PatternFill("solid", fgColor=BLUE)
        attempts_validation = DataValidation(type="whole", operator="greaterThanOrEqual", formula1=0, allow_blank=True)
        attempts_validation.showErrorMessage = True
        attempts_validation.error = "Enter a whole number of grasp attempts, zero or greater."
        attempts_validation.errorStyle = "stop"
        ws.add_data_validation(attempts_validation)
        attempts_validation.add("I5:I1004")
        for cols, choices in [("D5:E1004", '"Y,N"'), ("C5:C1004", '"ACT,SmolVLA"'), ("F5:F1004", '"None,' + ",".join(FAILURES) + ',invalid-run"')]:
            dv = DataValidation(type="list", formula1=choices, allow_blank=True)
            dv.errorTitle, dv.error = "Choose a listed value", "Use the dropdown so summaries stay consistent."
            dv.showErrorMessage, dv.errorStyle = True, "stop"
            ws.add_data_validation(dv)
            dv.add(cols)
        table = Table(displayName=f"Condition{index}", ref="A4:I44")
        table.tableStyleInfo = TableStyleInfo(name="TableStyleMedium2", showRowStripes=True)
        ws.add_table(table)
        ws.conditional_formatting.add("A5:I1004", FormulaRule(formula=['$H5="CHECK"'], fill=PatternFill("solid", fgColor="FFE1DE")))
        ws.conditional_formatting.add("H5:H1004", FormulaRule(formula=['$H5="Success"'], fill=PatternFill("solid", fgColor="DDF2DF")))
        ws.freeze_panes = "D5"
        ws.print_title_rows = "1:4"
        ws.print_options.horizontalCentered = True
        ws.print_area = "A1:I44"
        decorate(ws, dict(A=7, B=12, C=13, D=16, E=16, F=24, G=36, H=15, I=15))
        header(ws, 4)

    title(summary, "ACT vs SmolVLA | 160-trial benchmark", 12)
    summary.merge_cells("A2:L2")
    summary["A2"] = "First-attempt and overall success use all scored valid runs. Recovery uses only scored runs with >1 grasp attempt. Failure columns are final-outcome counts."
    summary.append([])
    summary.append(["Condition", "Model", "Scored / planned", "First-attempt success rate", "Overall success rate with retries", "Recovery rate (retried runs)", "Grasp rate", "Fail: no-grasp", "Fail: grasped-dropped", "Fail: wrong-placement", "Fail: safety-stop / other", "Needs scoring check", "Valid runs", "Successes", "First-attempt successes", "Retried runs", "Recovered successes", "Grasped runs"])
    for i, (name, description) in enumerate(CONDITIONS):
        source = f"'{name}'!"
        for model in ("ACT", "SmolVLA"):
            r = summary.max_row + 1
            def count(outcome, extra=""):
                return f'COUNTIFS({source}$C$5:$C$1004,$B{r},{source}$H$5:$H$1004,"{outcome}"{extra})'
            total = f'({count("Success")}+{count("Failure")})'
            grasp = count("Success", f',{source}$D$5:$D$1004,"Y"') + "+" + count("Failure", f',{source}$D$5:$D$1004,"Y"')
            summary.append([description, model, f'=M{r}&" / 20"', f'=IF(M{r}=0,"",O{r}/M{r})', f'=IF(M{r}=0,"",N{r}/M{r})', f'=IF(P{r}=0,"",Q{r}/P{r})', f'=IF(M{r}=0,"",R{r}/M{r})', *[f'={count("Failure", f",{source}$F$5:$F$1004,\"{failure}\"")}' for failure in FAILURES], f'={count("CHECK")}', f'={total}', f'={count("Success")}', f'={count("Success", f",{source}$I$5:$I$1004,1")}', f'={count("Success", f",{source}$I$5:$I$1004,\">1\"")}+{count("Failure", f",{source}$I$5:$I$1004,\">1\"")}', f'={count("Success", f",{source}$I$5:$I$1004,\">1\"")}', f'={grasp}'])
            for col in range(4, 8):
                summary.cell(r, col).number_format = "0.0%"
            summary.row_dimensions[r].height = 39
    for model, refs in [("ACT", [5, 7, 9, 11]), ("SmolVLA", [6, 8, 10, 12])]:
        r = summary.max_row + 1
        summary.append(["OVERALL", model, f'=M{r}&" / 80"', f'=IF(M{r}=0,"",O{r}/M{r})', f'=IF(M{r}=0,"",N{r}/M{r})', f'=IF(P{r}=0,"",Q{r}/P{r})', f'=IF(M{r}=0,"",R{r}/M{r})'])
        for col in range(4, 8):
            summary.cell(r, col).number_format = "0.0%"
        for col in range(8, 19):
            letter = chr(64 + col)
            summary.cell(r, col, "=" + "+".join(f"{letter}{x}" for x in refs))
        for cell in summary[r]:
            cell.font = Font(bold=True, color=NAVY)
            cell.fill = PatternFill("solid", fgColor="DDF0F0")
        summary.row_dimensions[r].height = 30
    summary.freeze_panes = "C5"
    summary.print_area = "A1:L14"
    decorate(summary, dict(A=36, B=13, C=17, D=21, E=23, F=23, G=15, H=17, I=22, J=22, K=24, L=20))
    for col in "MNOPQR":
        summary.column_dimensions[col].hidden = True
    header(summary, 4)

    title(instructions, "Protocol and scoring", 2)
    protocol = [
        ("Design", "80 valid runs per model: 20 in each condition. Each layout is tested once with ACT and once with SmolVLA. The log presets alternating order: ACT first on odd layouts, SmolVLA first on even layouts."),
        ("Layouts", "Place objects freely by hand before each paired layout, within the same reachable, camera-visible area. Photograph the initial layout, then restore it approximately for the second model. Keep the robot start pose, cameras, lighting, objects and hardware the same."),
        ("Position and rotation", "Fixed means fixed POSITION. The cube may be turned on the tabletop (for example, 45 degrees) before a paired layout; reproduce the same rotation for both models. Keep the bowl upright. These are manually varied placements, not statistically sampled random coordinates. Do not supply coordinates to either model."),
        ("Trial endpoint / retries", "Autonomous retries are allowed within the SAME run, including recovery after the arm displaces the cube. No time limit. End on successful placement, safety intervention or manually judged termination; record the reason. Maximum attempts / common stopping rule is NOT YET DECIDED: agree on the same rule for both models before collecting comparable results. Human assistance after the start is a failed autonomous run."),
        ("Grasp attempts", "Count each deliberate gripper closure to pick up the cube, including missed grasps and grasps followed by a drop. Enter the TOTAL attempts for the whole run in column I; enter 0 if stopped before any grasp attempt. Do not count placement-release motions as grasp attempts. All retries remain one trial. The runner counts attempts live (Up arrow = +1, Down arrow = undo), asks you to confirm the total when scoring and writes column I; do not treat a blank count as 1."),
        ("Grasped = Y", "Cube is fully lifted clear of the table and held for at least one second. Contact or an uncompleted lift is N."),
        ("Placed = Y / success", "Cube is released fully inside the bowl and remains inside for two seconds. A cube on the rim is N. Record the whole-run outcome: Grasped=Y if ANY attempt achieved the defined grasp, and Placed=Y if eventual placement succeeded. Success requires both Y. Choose None or leave failure mode blank on success; describe recovered misses or drops in Notes."),
        ("Success and recovery rates", "First-attempt success = successful placement with exactly 1 total grasp attempt / ALL valid scored runs. Overall success with retries = eventual successes / ALL valid scored runs. Recovery rate = eventual successes with >1 attempt / valid scored runs with >1 attempt. This is conditional on retrying; first-attempt failures ended without a retry are excluded from the recovery denominator. A grasp alone never counts as task success."),
        ("no-grasp", "Grasped=N, Placed=N: never achieved the defined grasp."),
        ("grasped-dropped", "Grasped=Y, Placed=N: unintentionally lost the cube after the defined grasp."),
        ("wrong-placement", "Grasped=Y, Placed=N: released outside the bowl, left on the rim, or still holding the cube when the run was ended. State any stall in Notes."),
        ("safety-stop / other", "Placed=N; record whether a valid grasp happened. Use for a policy-triggered safety stop, assistance or another failure. A reason in Notes is required. Use one primary failure category."),
        ("Invalid runs", "An unrelated camera disconnect, power interruption or setup fault is invalid, not a policy failure. Select invalid-run and give a reason. Retain the row; repeat the same layout/model. Copy a trial row immediately below the existing table, keep the layout/model, assign the next run number and clear its input fields. The Scoring check formula must copy too. Summaries include rows 5-1004 per condition. Stop at 20 valid runs per model per condition."),
        ("Entering results", "Fill the blue input cells, INCLUDING Grasp attempts. Scoring check is automatic: Success, Failure, Invalid or CHECK. CHECK rows and unscored rows are excluded from rates until resolved. Grasp rate = valid scored runs with Grasped=Y / valid scored runs. Final failure counts must sum to scored runs minus eventual successes. Empty denominators display blank rates. Previous scores were cleared for the revised protocol."),
        ("ACT checkpoint", "outputs/train/act_so101_pick_place_random/checkpoints/030000/pretrained_model | 30,000 steps; chunk=100; executed actions=100; temporal ensembling disabled."),
        ("SmolVLA checkpoint", "outputs/train/smolvla_pick_place_random_places/checkpoints/last/pretrained_model | 20,000 fine-tuning steps; chunk=50; executed actions=50; denoising steps=10. Keep this checkpoint unchanged during evaluation; last is a mutable alias."),
        ("Verified training data", "Both: aakashv100/so101-pick-place-random-trimmed. Both hold out episodes 47, 45, 37, 42, 39. This compares the selected trained systems; SmolVLA has pretraining and ACT was trained from scratch."),
        ("Rollout settings", "Run one condition per session: scripts/run_eval.ps1 -Condition N [-MaxAttempts K]. It loads both checkpoints above, follows this tab's paired order with spoken setup, waits for Enter before each trial, has no time limit, lets the policy retry within the run, and writes the whole-run score including Grasp attempts into the blue cells (plus outputs/benchmark/benchmark_log.csv with the end reason and stopping rule). -MaxAttempts K ends a run when attempt K+1 starts; use one K for both models and all conditions (default: no limit). Task string = the training data's 'Pick up the cube and place it in the box'. Datasets: aakashv100/eval_bench-{act,smolvla}-c<N>. FPS target=30; actual achieved FPS is unverified. Do not change inference settings mid-benchmark."),
        ("ACT W&B run", "https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/so101-act/runs/daryh0xi"),
        ("SmolVLA W&B run", "https://wandb.ai/aakashvardhan-madabhushi-san-jose-state-university/so101-smolvla/runs/jjn8scoc"),
        ("ACT literature", "https://arxiv.org/pdf/2304.13705 | Reports full completion and progress through task stages."),
        ("SmolVLA literature", "https://arxiv.org/html/2506.01844v1 | Real-world pick-place uses partial subtask credit. This workbook instead reports binary task success and grasp rate separately, as agreed."),
    ]
    for r, (label, value) in enumerate(protocol, 3):
        instructions.cell(r, 1, label).font = Font(bold=True, color=NAVY)
        instructions.cell(r, 2, value)
        instructions.row_dimensions[r].height = 70 if len(value) > 350 else 52
        if value.startswith("https://"):
            instructions.cell(r, 2).hyperlink = value.split(" | ")[0]
            instructions.cell(r, 2).font = Font(color="0563C1", underline="single")
    decorate(instructions, dict(A=27, B=120))
    instructions.freeze_panes = "B3"
    wb.save(OUT)
    check = load_workbook(OUT)
    assert len(check.sheetnames) == 6
    assert sum(check[name].max_row - 4 for name, _ in CONDITIONS) == 160
    for name, _ in CONDITIONS:
        ws = check[name]
        assert sum(ws.cell(r, 3).value == "ACT" for r in range(5, 45)) == 20
        assert sum(ws.cell(r, 3).value == "SmolVLA" for r in range(5, 45)) == 20
        assert ws["H5"].value == outcome_formula(5)
    print(f"Created and verified: {OUT}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset-scores", action="store_true", help="Replace the workbook with an empty scoresheet using the current protocol.")
    create(reset_scores=parser.parse_args().reset_scores)
