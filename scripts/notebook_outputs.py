"""Create six executable notebooks and capture actual in-process IPython outputs."""

from io import BytesIO
from base64 import b64encode
import nbformat
from nbconvert import HTMLExporter
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
import matplotlib.pyplot as plt
from src.utils.paths import ROOT


def generate():
    """Execute independent study cells; never fabricate outputs."""
    cells = [
        (
            "01_source_review",
            "Inspect UCI source and verify source checksum.",
            [
                'from scripts.download import download\nfrom src.data.reviews import load_raw, ARCHIVE\nimport hashlib\ndownload()\nraw=load_raw()\nprint("Publisher archive SHA256",hashlib.sha256(ARCHIVE.read_bytes()).hexdigest())\nprint(raw.shape)\nprint(raw.groupby(["source","label"]).size())'
            ],
        ),
        (
            "02_clean_and_partition",
            "Clean duplicates, preserve sentiment cues and use disjoint strata.",
            [
                'from src.data.reviews import split_data\na,b,c,quality=split_data()\nprint(quality)\nprint("Overlap",len(set(a.text)&set(b.text)),len(set(a.text)&set(c.text)),len(set(b.text)&set(c.text)))\nprint(a.groupby(["source","label"]).size())'
            ],
        ),
        (
            "03_feedback_patterns",
            "Examine word lengths by sentiment and source, test a difference.",
            [
                'from src.data.reviews import split_data\nimport pandas as pd\nimport matplotlib.pyplot as plt\nfrom scipy.stats import mannwhitneyu\na,b,_,_=split_data(); d=pd.concat([a,b]); d["words"]=d.text.str.split().str.len()\nprint(d.groupby("label").words.describe())\nprint(mannwhitneyu(d[d.label==0].words,d[d.label==1].words))\npd.crosstab(d.source,d.label).plot.bar(color=["#D39330","#147D64"]);plt.title("Development source and label");plt.show()',
                'd.boxplot(column="words",by="label",vert=False);plt.title("Word count by sentiment");plt.show()',
            ],
        ),
        (
            "04_lexical_features",
            "Fit distinct word and character n-gram feature union on training only.",
            [
                "from src.data.reviews import split_data\nfrom src.features.sentiment import feature_union\na,b,_,_=split_data(); vector=feature_union(); train_features=vector.fit_transform(a.text);val_features=vector.transform(b.text)\nprint(train_features.shape,val_features.shape)\nprint(vector.get_feature_names_out()[:18])"
            ],
        ),
        (
            "05_model_and_escalation",
            "Compare three model families and validation screening threshold.",
            [
                'from src.pipeline import run\nimport pandas as pd\nm=run();print(pd.DataFrame(m["models"])[["model","macro_f1","cv_f1","cv_sd"]])\nprint(m["selected"]);print(m["escalation"])'
            ],
        ),
        (
            "06_heldout_evaluation",
            "Inspect actual untouched holdout metrics, source diagnostics and one sentiment prediction.",
            [
                'import json,joblib\nfrom src.models.experiment import predict_one\nfrom IPython.display import Image,display\nm=json.load(open("models/metrics.json"));print(m["test"]);print(m["by_source"]);display(Image(filename="models/charts/confusion_matrix.png"));display(Image(filename="models/charts/precision_recall.png"))',
                'artifact=joblib.load("models/sentiment.joblib"); print(predict_one(artifact["pipeline"],"the product broke after one day",artifact["threshold"]))',
            ],
        ),
    ]
    pre = "import os, sys\nfrom pathlib import Path\nif not Path('src').exists(): os.chdir(Path.cwd().parent)\nsys.path.insert(0,str(Path.cwd()))"
    for name, intro, code in cells:
        n = nbformat.v4.new_notebook(
            cells=[
                nbformat.v4.new_markdown_cell("# " + name + "\n" + intro + "\nExplain the results in your own words."),
                nbformat.v4.new_code_cell(pre),
            ]
            + [nbformat.v4.new_code_cell(c) for c in code],
            metadata={
                "kernelspec": {"display_name": "Python 3", "name": "python3", "language": "python"},
                "execution_environment": "Actual IPython in-process output. Standard Jupyter kernel local rerun pending.",
            },
        )
        shell = InteractiveShell.instance()
        shell.reset(new_session=False)
        plt.switch_backend("Agg")
        for j, cell in enumerate([c for c in n.cells if c.cell_type == "code"], 1):
            with capture_output() as cap:
                out = shell.run_cell(cell.source, store_history=False)
            if out.error_in_exec or out.error_before_exec:
                raise RuntimeError(str(out.error_in_exec or out.error_before_exec))
            cell.execution_count = j
            if cap.stdout:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stdout", text=cap.stdout))
            if cap.stderr:
                cell.outputs.append(nbformat.v4.new_output("stream", name="stderr", text=cap.stderr))
            for item in cap.outputs:
                cell.outputs.append(nbformat.v4.new_output("display_data", data=item.data, metadata=item.metadata))
            for num in plt.get_fignums():
                f = BytesIO()
                plt.figure(num).savefig(f, format="png", bbox_inches="tight")
                plt.close(num)
                cell.outputs.append(
                    nbformat.v4.new_output(
                        "display_data", data={"image/png": b64encode(f.getvalue()).decode()}, metadata={}
                    )
                )
        nbformat.write(n, ROOT / "notebooks" / f"{name}.ipynb")
        body, _ = HTMLExporter().from_notebook_node(n)
        (ROOT / "notebooks_html" / f"{name}.html").write_text(body)
        print("Executed", name, flush=True)


if __name__ == "__main__":
    generate()
