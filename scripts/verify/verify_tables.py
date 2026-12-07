"""Compare the manuscript's local measurements with archived JSON.

Run with the manuscript alongside the repository, or use --paper-dir to select
both release TeX sources. External literature rows are outside this numerical audit.
"""
import argparse
import json
import hashlib
import re
from collections import Counter
from pathlib import Path
from statistics import mean

from gateprop_vad.artifacts import artifact_root

REPO = Path(__file__).resolve().parents[2]
BB = ("InternVL2.5-8B", "Qwen2.5-VL-7B", "InternVL3-8B")
LR, S1V, S1 = "HiProbeLR_C1_hp", "v2_SphereRidge_hp", "v2_Sphere_GLASP_GateOnly"
S2, VIS, FULL, PVZ = "v3_SPFTAP_GLASP_GateOnly", "v4_HybMIL_hp", "v4_HybMIL_GLASP_GateOnly", "v4_HybMIL_GLASP_OnlineUnsup"
TRANSFER = ("v2_Base_hp", "v2_SourceCal_GLASP_GateOnly", "v3_SPFTAP_SourceCal_GateOnly",
            "v4_HybMIL_SourceCal_GateOnly", "v4_HybMIL_SourceCal_Floor25", "v4_HybMIL_OnlineUnsup")


def load(folder, name):
    return json.loads((folder / (name + ".json")).read_bytes())


def config(label):
    backbone = BB[0] if "2.5" in label and "Qwen" not in label else BB[1] if "Qwen" in label else BB[2]
    if "Sem4" in label or "mid-depth" in label:
        spec = "Sem4_16_18_20_24"
    elif "Canon4" in label or "spaced" in label:
        spec = "Canon4_3_11_20_27" if backbone == BB[0] else "Canon4_3_10_17_24"
    elif "16" in label:
        spec = "L16"
    elif "17,24" in label or "R_5" in label:
        spec = "R5_17_24"
    else:
        spec = "L24"
    return backbone, spec


def comparison(receipt):
    interval = receipt.get("paired_95ci_pp", receipt.get("ci95_pp"))
    return [receipt["delta_pp"], *interval]


def score(panel, spec, arm, metric):
    return panel["scores_pct"][f"{spec}_{arm}"][metric]


def difference(panel, spec, a, b, metric):
    return comparison(panel["comparisons"][f"{spec}_{a}_minus_{spec}_{b}"][metric])


class Audit:
    def __init__(self, paper):
        self.tables = {}
        self.counts = Counter()
        self.errors = []
        self.sources = []
        for fname in ("main.tex", "supplement.tex"):
            fpath = paper / fname
            if fpath.is_file():
                text = fpath.read_text(encoding="utf-8")
                self.sources.append((fname, text))
                for tbl in re.finditer(r"\\begin\{table\*?\}(.*?)\\end\{table\*?\}", text, re.S):
                    label = re.search(r"\\label\{tab:([^}]+)\}", tbl[1])[1]
                    rows = []
                    for i, line in enumerate(tbl[1].splitlines(), text.count("\n", 0, tbl.start()) + 1):
                        if "&" in line and r"\\" in line:
                            rows.append((f"{fname}:{i}", [x.strip() for x in line.split("&")]))
                    self.tables[label] = rows
        self.source = "\n".join(t for _, t in self.sources)

    def prose(self, anchor, pattern, values):
        hits = []
        for fname, text in self.sources:
            for i, line in enumerate(text.splitlines(), 1):
                if anchor in line:
                    hits.append((fname, i, line))
        if len(hits) != 1:
            raise ValueError(f"Expected one paragraph containing {anchor!r}, found {len(hits)}")
        fname, number, line = hits[0]
        match = re.search(pattern, line)
        if match is None:
            raise ValueError(f"{fname}:{number}: missing values after {anchor!r}")
        self.table = "Operating points and controls in text"
        self.check((f"{fname}:{number}", list(match.groups())), range(len(match.groups())), values)

    def rows(self, table, pattern, count):
        self.table = table
        rows = [row for row in self.tables[table] if re.search(pattern, row[1][0])]
        if len(rows) != count:
            raise ValueError(f"{table}: found {len(rows)} rows, expected {count}")
        return rows

    def check(self, row, cells, values):
        loc, columns = row
        if isinstance(cells, int):
            cells = [cells]
        raw = " ".join(columns[i] for i in cells)
        raw = re.sub(r"\\multicolumn\{\d+\}\{[^}]*\}", "", raw)
        raw = re.sub(r"(?<=\d),(?=\d{3}(?:[^\d.]|$))", "", raw)
        raw = raw.replace("--", " ")
        nums = re.findall(r"[-+]?(?:\d+\.\d+|\d+)", raw)
        if len(nums) != len(values):
            raise ValueError(f"{loc}: {cells}: parsed {nums}, expected {values}")
        for actual, expected in zip(nums, values):
            self.counts[self.table] += 1
            precision = len(actual.partition(".")[2])
            if float(actual) != float(f"{expected:.{precision}f}"):
                self.errors.append(f"{loc} {self.table} {actual} vs JSON {expected}")


def check_paper(paper, results):
    audit = Audit(paper)
    v4 = load(results, "unified_v4_converged_xd267_results")["backbones"]
    route = load(results, "routeA_controlled_ablations")["backbones"]
    revision = results.parent / "experiments/revision_20261129"
    zt = load(revision, "zero_train_replay")
    streams = ("ucf", "xd", "sh")
    revname = {BB[0]: "internvl25", BB[1]: "qwen", BB[2]: "internvl"}
    study = results / "development_refit_20261204"
    panels = load(study, "evaluation")["panels"]
    selections = load(study, "selection_lock")["decisions"]
    names = {"Qwen2.5-VL": "qwen", "Qwen": "qwen", "InternVL3": "internvl3", "IVL3": "internvl3",
             "InternVL2.5": "internvl25", "IVL2.5": "internvl25"}
    fusion = {"training calibration": "gate_only", "train calibration": "gate_only",
              "train cal.": "gate_only", "mean centering": "centered",
              "mean cnt.": "centered", "partial centering": "floor25",
              "standardization": "online_unsup", "standard.": "online_unsup"}
    endpoints = {"UCF-290": ("ucf", "auc"), "XD-800": ("xd", "ap"), "SH-196": ("sh", "within")}
    has_supp = "supp_sota" in audit.tables

    # Main Table I (clean SOTA table: 3 development-selected local rows)
    if has_supp:
        for row in audit.rows("main_sota", r"^\\rowcolor", 3):
            bb_label = row[1][1].split("-")[0]
            bb_key = names[bb_label] if bb_label in names else ("qwen" if "Qwen" in row[1][1] else "internvl25" if "2.5" in row[1][1] else "internvl3")
            expected = [panels[f"{bb_key}__{ds}"]["official"]["scores"]["Full"][m]
                        for ds, m in (("ucf", "auc"), ("xd", "ap"), ("sh", "within"))]
            audit.check(row, range(4, 7), expected)

    # Main Table II (dev_refit: point estimates + full 95% CIs + Within-AUC prior gain)
    seen = set()
    for row in audit.rows("dev_refit", r"^(UCF-290|XD-800|SH-196|$)", 9):
        domain = row[1][0].split()[0] if row[1][0] else ""
        if domain:
            ds, metric = endpoints[domain]
        if has_supp:
            bb_cell = row[1][1]
            bb_name = bb_cell.split(" (")[0]
            key = names[bb_name] + "__" + ds
            seen.add(key)
            chosen = selections[key]["selection"]
            layer_nums = re.findall(r"L_\{(\d+)\}", bb_cell)
            audit.counts["dev_refit"] += 1
            if not layer_nums or int(layer_nums[0]) != chosen["layer"]:
                audit.errors.append(f"{key}: layer {layer_nums} vs lock {chosen['layer']}")
            rule_part = bb_cell.split(",", 1)[1].rstrip(")").strip() if "," in bb_cell else row[1][2]
            if fusion[rule_part.lower()] != chosen["mode"]:
                audit.errors.append(f"{key}: fusion rule {rule_part!r} disagrees with the development lock")
            metric_data = panels[key]["official"]
            values = [metric_data["scores"][arm][metric] for arm in ("S1", "S2", "Visual", "Full")]
            for col_i, (arm, m_key) in ((6, ("S1", metric)), (7, ("S2", metric)), (8, ("Visual", "within"))):
                diff = metric_data["paired"][arm][m_key]
                values.extend([diff["delta"], *diff["ci95"]])
                has_star = "*" in row[1][col_i]
                audit.counts["dev_refit"] += 1
                if has_star != (diff["ci95"][0] > 0):
                    audit.errors.append(f"{key}/{arm}/{m_key}: star marker {has_star} vs CI {diff['ci95']}")
            audit.check(row, range(2, 9), values)
        else:
            name, layer, rule = row[1][1:4]
            key = names[name] + "__" + ds
            seen.add(key)
            chosen = selections[key]["selection"]
            audit.check(row, 2, [chosen["layer"]])
            if fusion[rule.lower()] != chosen["mode"]:
                audit.errors.append(f"{key}: fusion rule disagrees with the development lock")
            metric_data = panels[key]["official"]
            values = [metric_data["scores"][arm][metric] for arm in ("S1", "S2", "Visual", "Full")]
            for arm in ("S1", "S2"):
                diff = metric_data["paired"][arm][metric]
                values.extend([diff["delta"], *diff["ci95"]])
            audit.check(row, range(4, 10), values)
    if seen != set(selections):
        raise ValueError("Primary table does not cover the nine locked configurations")

    # Supp Table S-II (full 95% CIs for development-selected models)
    if has_supp:
        for row in audit.rows("supp_dev_ci", r"^(UCF-290|XD-800|SH-196|)$", 9):
            domain, name, layer, rule = row[1][:4]
            if domain:
                ds, metric = endpoints[domain]
            key = names[name] + "__" + ds
            chosen = selections[key]["selection"]
            audit.check(row, 2, [chosen["layer"]])
            if fusion[rule.lower()] != chosen["mode"]:
                audit.errors.append(f"{key}: supp fusion rule disagrees with the development lock")
            metric_data = panels[key]["official"]
            values = [metric_data["scores"][arm][metric] for arm in ("S1", "S2", "Visual", "Full")]
            for arm in ("S1", "S2"):
                diff = metric_data["paired"][arm][metric]
                values.extend([diff["delta"], *diff["ci95"]])
            audit.check(row, range(4, 10), values)

    historical_xd = {
        r"IVL2.5 (four mid-depth layers)": ("internvl25", BB[0], "Sem4_16_18_20_24"),
        r"IVL2.5 $L_{16}$": ("internvl25", BB[0], "L16"),
        r"Qwen $L_{24}$": ("qwen", BB[1], "L24"),
        r"IVL3 $L_{24}$": ("internvl3", BB[2], "L24"),
    }
    if has_supp:
        # Main Table VI: 3 dev-selected XD 20%-prevalence rows
        for row in audit.rows("xd_standard", r"^(Qwen|InternVL|IVL)", 3):
            bb_name = row[1][0].split(" (")[0]
            key = names[bb_name] + "__xd"
            layer_nums = re.findall(r"L_\{(\d+)\}", row[1][0])
            if not layer_nums or int(layer_nums[0]) != selections[key]["selection"]["layer"]:
                raise ValueError(f"XD audit layer disagrees with selection lock: {row[1][0]}")
            panel = panels[key]
            values = [panel[g]["at_20pct"]["scores"]["Full"]["ap"] for g in ("267", "533")]
            for col_i, arm in ((5, "S1"), (8, "S2")):
                values.extend(panel[g]["at_20pct"]["paired"][arm]["ap"]["delta"] for g in ("267", "533"))
                diff = panel["gain_533_minus_267"][arm]
                values.append(diff["delta"])
                has_star = "*" in row[1][col_i]
                audit.counts["xd_standard"] += 1
                if has_star != (diff["ci95"][0] > 0):
                    audit.errors.append(f"{key}/{arm}: XD star marker {has_star} vs CI {diff['ci95']}")
            audit.check(row, range(1, 9), values)

    xd_full_tbl = "supp_xd_standard" if has_supp else "xd_standard"
    for row in audit.rows(xd_full_tbl, r"^(IVL|Qwen|InternVL)", 7):
        label = row[1][0]
        if label in historical_xd:
            bb, archived_name, spec = historical_xd[label]
            key = f"historical__{bb}__{spec}"
            for group, archived_group in (("267", "xd_disjoint267"), ("533", "xd_shared533")):
                previous = v4[archived_name]["in_domain"][archived_group]
                for arm, archived_arm in (("S1", S1), ("S2", S2), ("Full", FULL)):
                    actual = panels[key][group]["observed"]["scores"][arm]["ap"]
                    expected = score(previous, spec, archived_arm, "ap")
                    audit.counts["Historical XD replay"] += 1
                    if round(actual, 2) != expected:
                        audit.errors.append(f"{key}/{group}/{arm}: raw AP {actual} vs original {expected}")
        else:
            bb = names[label.split()[0]]
            key = bb + "__xd"
            if label.split()[-1] != "$L_{" + str(selections[key]["selection"]["layer"]) + "}$":
                raise ValueError(f"XD audit layer disagrees with the selection lock: {label}")
        audit.table = xd_full_tbl
        panel = panels[key]
        values = [panel[group]["at_20pct"]["scores"]["Full"]["ap"] for group in ("267", "533")]
        for arm in ("S1", "S2"):
            values.extend(panel[g]["at_20pct"]["paired"][arm]["ap"]["delta"] for g in ("267", "533"))
            diff = panel["gain_533_minus_267"][arm]
            values.extend([diff["delta"], *diff["ci95"]])
        audit.check(row, range(1, 9), values)

    def archived_control(bb, ds, gate):
        if ds == "sh":
            filename = dict(zip(BB, ("internvl25_sh_results", "shanghai_seeded_controls", "internvl_sh_results")))[bb]
            rows = load(results, filename)["results"]
            key = "In-Domain: Gated-LASP-VAD (R5)" if gate else next(k for k in rows if "MLP_4M" in k and ("hp" in k or "HiProbe9" in k))
            return rows[key]["auc"], rows[key]["ap"]
        if bb == BB[1]:
            filename = "gated_lasp_official_bootstrap" if ds == "ucf" else "xd_violence_official_results"
            key = (("Gated_LASP_VAD_R5_g15" if gate else "P2_nssd_classbal_pure") if ds == "ucf"
                   else ("GatedLASP_R5_unif_g15" if gate else "MLP_4M_hp"))
        else:
            filename = revname[bb] + "_" + ("ucf_official290_results" if ds == "ucf" else "xd_official800_results")
            key = "MLP_4M_hp"
        scores = load(results, filename)["scores_pct"]
        return tuple(mean(scores[f"{key}_{seed}"][m] for seed in (42,234,2026)) for m in ("roc_auc","ap"))

    sota_tbl = "supp_sota" if has_supp else "main_sota"
    for row in audit.rows(sota_tbl, r"^(?:LR |4(?:\.5)?M Nonlinear|\\rowcolor)", 18):
        first, second = row[1][:2]
        bb, spec = config(second + first)
        if first.startswith("LR") and bb == BB[0]:
            spec = "Sem4_16_18_20_24"
        expected = []
        for ds in streams:
            panel = v4[bb]["in_domain"][ds]
            if "FTAP}" in first:
                a = zt[bb.lower()][ds]
                auc, ap = a["auc"], a["ap"]
            elif "MLP" in first or "SGD" in first:
                auc, ap = archived_control(bb, ds, "SGD" in first)
            else:
                arm = LR if first.startswith("LR") else FULL
                auc, ap = [score(panel,spec,arm,k) for k in ("roc_auc","ap")]
            expected.extend([ap,auc] if ds == "xd" else [auc,ap])
        audit.check(row, range(5,11), expected)

    for row in audit.rows("supp_ablation_boot" if has_supp else "ablation_boot", r"^(UCF|XD|SH|$)", 10):
        items = row[1]
        if items[0]:
            ds = items[0].lower()
        bb, spec = config(" ".join(items[1:3]))
        metric = "ap" if ds == "xd" else "roc_auc"
        panel = v4[bb]["in_domain"][ds]
        values = [score(panel, spec, arm, metric) for arm in (S1, S2, FULL)]
        for arm in (S1, S2):
            values.extend(difference(panel, spec, FULL, arm, metric))
        audit.check(row, range(3, 8), values)

    for row in audit.rows("supp_controlled_ablation" if has_supp else "controlled_ablation", r"(?:UCF|XD|SH) (?:IVL|Qwen)", 12):
        label = row[1][0]
        ds = re.search(r"(UCF|XD|SH) (?:IVL|Qwen)", label)[1].lower()
        bb, spec = config(label)
        metric = "ap" if ds == "xd" else "roc_auc"
        ctrl = route[bb][ds][spec]
        scores, comparisons = ctrl["scores_pct"], ctrl["comparisons"]
        values = []
        for kind, smooth in (("Vis", "nohp"), ("GLASP", "nohp"), ("GLASP", "hp9")):
            before, after = (f"{prefix}_{kind}_W3_{smooth}" for prefix in ("PostLogit", "PreFeat"))
            if smooth == "nohp":
                values.extend([scores[before][metric], scores[after][metric]])
            values.extend(comparison(comparisons[f"{after}_minus_{before}"][metric]))
        audit.check(row, range(1, 8), values)

    if has_supp:
        # Main Table III (clean single-metric cross-dataset transfer)
        direction = ""
        for row in audit.rows("cross", r"^(UCF|XD|\(AP\)|\(AUC\)|$)", 6):
            if "UCF" in row[1][0] or "XD" in row[1][0]:
                direction = "ucf_to_xd" if "UCF$\\to$XD" in row[1][0] else "xd_to_ucf"
            bb, spec = config(row[1][1])
            m = "ap" if direction == "ucf_to_xd" else "roc_auc"
            panel = v4[bb]["cross_domain"][direction]
            diff = difference(panel, spec, TRANSFER[3], TRANSFER[2], m)
            values = [score(panel, spec, arm, m) for arm in TRANSFER[:4]] + [diff[0]]
            audit.check(row, range(2, 7), values)
            has_star = "*" in row[1][6]
            has_dag = r"\dagger" in row[1][6]
            audit.counts["cross"] += 2
            if has_star != (diff[1] > 0) or has_dag != (diff[2] < 0):
                audit.errors.append(f"cross {direction}/{bb}: markers ({has_star},{has_dag}) vs CI {diff[1:]}")

    for row in audit.rows("supp_cross" if has_supp else "cross", r"(UCF|XD)\$\\to", 6):
        bb,spec = config(row[1][1])
        direction = "ucf_to_xd" if "800" in row[1][0] else "xd_to_ucf"
        metrics = ("ap","roc_auc") if direction == "ucf_to_xd" else ("roc_auc","ap")
        panel = v4[bb]["cross_domain"][direction]
        values = [score(panel,spec,arm,m) for arm in TRANSFER[:4] for m in metrics]
        values += [score(panel,spec,arm,metrics[0]) for arm in TRANSFER[4:]]
        values += difference(panel,spec,TRANSFER[3],TRANSFER[2],metrics[0])
        audit.check(row,range(3,9),values)

    for i,row in enumerate(audit.rows("supp_xd_disjoint" if has_supp else "xd_disjoint", r"(IVL|Qwen)", 7)):
        bb,spec = config(row[1][0])
        if i < 4:
            panel = v4[bb]["in_domain"]["xd_disjoint267"]
            arms = (LR,S1,S2,FULL)
            d = route[bb]["xd"][spec]["xd_267_vs_533_did"]["Full_vs_S1"]
            tail = [score(v4[bb]["in_domain"]["xd_shared533"],spec,FULL,"ap"),d["delta_xd533_pp"],d["did_533_minus_267_pp"],*d["did_95ci_pp"]]
        else:
            panel = v4[bb]["cross_domain"]["ucf_to_xd_disjoint267"]
            arms = TRANSFER[:4]
            other = v4[bb]["cross_domain"]["ucf_to_xd"]
            tail = [score(other,spec,arms[3],"ap"),difference(other,spec,arms[3],arms[1],"ap")[0]]
        values = [score(panel,spec,arm,"ap") for arm in arms] + [score(panel,spec,arms[3],"roc_auc")]
        values += [v for arm in arms[:3] for v in difference(panel,spec,arms[3],arm,"ap")]
        audit.check(row,range(1,9),values+tail)

    subset = results / "benchmark_forensics"
    pair_data = load(subset, "sh199_internvl3_format")
    row, = audit.rows("sh_meta", r"^InternVL3", 1)
    audit.check(row, range(1, 4), [pair_data[k] for k in ("pooled_auc", "pooled_ap", "within_auc")])
    audit.prose("Cross-format pairs account for", r"Cross-format pairs account for ([\d.]+)\\%.*?with ([\d.]+)\\% AUC",
                [pair_data["cross_format_pair_share_pct"], pair_data["cross_format_auc"]])
    meta = load(subset,"shanghai_scene_preflight")["scores"]
    extra = load(results,"shanghaitech_extra_results")
    for i,row in enumerate(audit.rows("sh_meta", r"^(Constant|Scene |File-source |Four-layer|\$L_)",6)):
        if i < 3:
            x = meta[("constant","scene_train_prevalence","source_type_train_prevalence")[i]]
            values = [x[k] for k in ("pooled_frame_auc_pct","pooled_frame_ap_pct","within_video_auc_pct")]
        elif i < 5:
            x = extra[("MLP_4M_hp","Lin_4L_GatedLASP10")[i-3]]
            values = [x[k] for k in ("auc","ap","within")]
        else:
            panel = v4[BB[1]]["in_domain"]["sh"]
            values = [score(panel,"L24",FULL,m) for m in ("roc_auc","ap")] + [panel["decompositions"]["L24_"+FULL]["within_macro_auc"]]
        audit.check(row,range(1,4),values)

    early28 = load(results,"internvl_earlystop_benchmark")
    early32 = load(results,"internvl25_earlystop_benchmark")
    latency = load(results,"logit_lens_quantitative_audit")["latency_benchmark_rtx4080s"]
    performance = ([early28[k] for k in ("b1_full28_seg_per_s","b1_earlystop24_seg_per_s")],
                   [early32[k] for k in ("sdpa32_seg_per_s","es28_b1_seg_per_s")],
                   [latency["zero_gen_logit_lens_"+k+"_ms_per_seg"] for k in ("gpu","cpu")],
                   [latency[f"qwen_ar_generate_{n}tok_ms_per_seg"] for n in (32,64)])
    for row,expected in zip(audit.rows("efficiency",r"^(28-layer|32-layer|Lexicon|Generation)",4), performance):
        audit.check(row,1,expected)
    dimension = early32["hidden_dim"]
    for row,expected in zip(audit.rows("efficiency",r"^(IVL2.5|Qwen/IVL3)",2),
                            ([4*dimension+1,dimension+1],[2*3584+1,3584+1])):
        audit.check(row,1,expected)

    scenes = load(revision,"ucsd_results")["scenes"]
    for i,row in enumerate(audit.rows("ucsd",r"^(Ped[12]|[0-9]+v|[0-9]+ videos|$)",6)):
        scene = scenes[f"UCSDped{i//3+1}"]
        entry = scene["metrics_pct"][("S2","Visual","Full")[i%3]]
        audit.check(row,range(2,7),[entry[k] for k in ("within_auc","pooled_auc","ap","frame_recall","frame_fpr")])

    budgets = load(revision, "matched_budget")
    budget_anchor = "On matched Qwen"
    small = [budgets[str(seed)] for seed in (29, 30, 31)]
    expected = [entry["auc"][model] for entry in small for model in ("RawLR", "Full")]
    audit.prose(budget_anchor, r"raw logistic and Full yield (.*?) AUC on", expected)
    audit.prose(budget_anchor, r"AUC on (\d+)-video draws \(seeds (\d+)--(\d+)\)",
                [len(small[0]["ids"]), min(int(k) for k in budgets if k.isdigit()),
                 max(int(k) for k in budgets if k.isdigit())])
    full = budgets["full"]
    audit.prose(budget_anchor, r"With all ([\d,]+) training videos the same comparison gives \\\(([\d./]+)\\\)",
                [len(full["ids"]), full["auc"]["RawLR"], full["auc"]["Full"]])

    alarm_rates = []
    for ds in ("ucf", "xd"):
        strata = load(revision, ds + "_normal_video_alerts")["strata"]
        alarm_rates.extend(100 * x["alerts"]["GateA"] / x["videos"] for x in strata)
    audit.prose("ascending thirds", r"gated Qwen FAR is (.*?) on XD", alarm_rates)
    controls = {ds: load(revision, ds + "_controls") for ds in ("ucf", "xd")}
    audit.prose("The prompt comparison", r"training clips \(UCF ([\d.]+), XD ([\d.]+)\)",
                [controls[ds]["train"]["constant"] for ds in ("ucf", "xd")])
    for key, pattern in (("GateA_minus_GateD", r"Bank A minus D is \$(.*?)\$"),
                         ("GateA_minus_ConstantA", r"the visual gate gains \$(.*?)\$")):
        audit.prose("The prompt comparison", pattern, comparison(controls["xd"]["comparisons"][key]["ap"]))
        lo, hi = controls["ucf"]["comparisons"][key]["roc_auc"]["paired_95ci_pp"]
        if not (lo <= 0 <= hi and "Both UCF intervals include zero" in audit.source):
            audit.errors.append(f"UCF {key}: interval claim vs JSON [{lo},{hi}]")
        audit.counts["Operating points and controls in text"] += 1
    audit.prose("Optional per-video standardization", r"standardization gives ([\d.]+)\\%",
                [score(v4[BB[0]]["in_domain"]["ucf"], "L16", PVZ, "roc_auc")])

    audit.table = "Standalone SH format-probe receipts"
    probe = load(subset, "gateprop_sh_format_probes")
    videos = probe["videos"]
    taps = {"qwen": {"L3", "L24"}, "internvl3": {"L3", "L24"}, "internvl25": {"L3", "L28"}}
    if len({row["id"] for row in videos}) != 238 or set(probe["backbones"]) != set(taps):
        raise ValueError("Incorrect video or backbone coverage in the format probe")
    scene_ids = {row["scene"] for row in videos}
    if len(scene_ids) != 13:
        raise ValueError("Expected 13 held-out format-probe scenes")
    ranges = {"original": [], "reencoded": []}
    labels = [row["source_format"] for row in videos]
    for backbone, entry in probe["backbones"].items():
        if set(entry["taps"]) != taps[backbone]:
            raise ValueError(f"Wrong format-probe layer axes for {backbone}")
        for layer, arms in entry["taps"].items():
            if set(arms) != set(ranges):
                raise ValueError(f"{backbone}/{layer}: incomplete format-probe arms")
            for side, metrics in arms.items():
                scores = metrics["oof_decision_scores"]
                if len(scores) != len(labels) or set(metrics["folds"]) != scene_ids:
                    raise ValueError(f"{backbone}/{layer}/{side}: invalid OOF axis")
                avi = [score for score, label in zip(scores, labels) if label == "AVI"]
                jpeg = [score for score, label in zip(scores, labels) if label == "JPEG"]
                wins = sum((p > n) + 0.5 * (p == n) for p in jpeg for n in avi)
                auc = 100.0 * wins / (len(jpeg) * len(avi))
                audit.counts[audit.table] += 1
                archived_auc = metrics["pooled_auc_pct"]
                if abs(auc - archived_auc) > 1e-10:
                    audit.errors.append(f"{backbone}/{layer}/{side}: {auc} vs JSON {archived_auc}")
                ranges[side].append(archived_auc)

    old_range = [min(ranges["original"]), max(ranges["original"])]
    h264_range = [min(ranges["reencoded"]), max(ranges["reencoded"])]
    pair = r"([\d.]+)--([\d.]+)\\%"
    audit.prose("Single-frame format-probe AUC on 238 ShanghaiTech training videos",
                rf"original AVI/JPEG: {pair}.*H\.264 re-encoding \({pair}",
                old_range + h264_range)
    audit.prose("A file-type indicator yields",
                rf"\({pair} AUC vs\.\\ {pair} on original files",
                h264_range + old_range)

    audit.table = "H.264 decode receipts"
    reencoding = load(subset, "sh_reencode_437_manifest")
    counts = (reencoding["total_videos"], len(reencoding["videos"]),
              sum(row["frames"] == row["original_frames"] for row in reencoding["videos"]))
    audit.counts[audit.table] += len(counts)
    if counts != (437, 437, 437):
        audit.errors.append(f"Unexpected H.264 conversion/length counts: {counts}")

    rates = []
    for scene_id in ("UCSDped1", "UCSDped2"):
        entry = scenes[scene_id]
        metric = entry["metrics_pct"]["Full"]
        fraction = entry["anomalous_frames"] / entry["frames"]
        rates.extend([metric["frame_recall"] * fraction + metric["frame_fpr"] * (1 - fraction), metric["frame_fpr"]])
    audit.prose("The full detector flags",
                r"The full detector flags ([\d.]+)\\% of all Ped1 frames and ([\d.]+)\\% of negative Ped1 frames\. Its Ped2 all-frame alert rate is ([\d.]+)\\%",
                rates[:3])

    # Controlled ablations Stages 1 & 2 verification (Tables 3, 4, 7, 10, S-VIII, S-IX)
    ctrl_dir = results / "controlled_ablations_20261204"
    s1_name = "stage1_controls"
    if (ctrl_dir / f"{s1_name}.json").is_file() and (ctrl_dir / "stage2_e2e_and_codec.json").is_file():
        s1 = load(ctrl_dir, s1_name)
        s2 = load(ctrl_dir, "stage2_e2e_and_codec")
        ds_map = {"UCF": ("ucf", "auc"), "UCF-290": ("ucf", "auc"),
                  "XD": ("xd", "ap"), "XD-800": ("xd", "ap"),
                  "SH-196": ("sh", "within")}
        ctrl_tbl = "prompt_gate_controls"
        if ctrl_tbl in audit.tables:
            cur_ds, cur_m = "", ""
            rows_1ab = [r for r in audit.tables[ctrl_tbl] if r[1][1] in names]
            if len(rows_1ab) != 9:
                raise ValueError(f"{ctrl_tbl}: found {len(rows_1ab)} rows, expected 9")
            audit.table = ctrl_tbl
            for row in rows_1ab:
                if row[1][0]:
                    cur_ds, cur_m = ds_map[row[1][0]]
                bb_key = names[row[1][1]]
                pkey = f"{bb_key}__{cur_ds}"
                d1a = s1["exp1a_equal_budget_hiprobe"][pkey]
                d1b = s1["exp1b_prompt_and_gate_9panels"][pkey]
                d2b = s2["part2b_generic_banks_9panels"][pkey]
                fb_hip = d1a["full_budget"]["scores"]["HiProbe_LN"][cur_m]
                fb_diff = d1a["full_budget"]["paired"]["Full_minus_HiProbe_LN"][cur_m]
                lb = d1a["low_budget"]
                lb_vals = [
                    lb["summary"]["HiProbe_LN"][cur_m]["mean"],
                    lb["summary"]["GateProp_BankA"][cur_m]["mean"],
                    lb["wins_BankA_over_HiProbe"],
                    lb["summary"]["GateProp_BankD"][cur_m]["mean"],
                    lb["wins_BankD_over_HiProbe"],
                ]
                bd_vis = d1b["paired"]["BankD_ProbGate_minus_Visual"]["within"]
                bg_vis = d2b["paired"]["BankG16_16x16_minus_Visual"]["within"]
                g_const = d1b["paired"]["BankA_ProbGate_minus_BankA_ConstGate"][cur_m]
                far_g = d1b["operating_point_tau99"]["BankA_ProbGate"]["normal_vfar"]
                far_u = d1b["operating_point_tau99"]["BankA_Ungated"]["normal_vfar"]
                vals = [fb_hip, fb_diff["delta"], *fb_diff["ci95"], *lb_vals,
                        bd_vis["delta"], bg_vis["delta"], g_const["delta"], far_g, far_u]
                for col_i, ci in ((3, fb_diff["ci95"]), (6, bd_vis["ci95"]), (7, bg_vis["ci95"]), (8, g_const["ci95"])):
                    audit.counts[ctrl_tbl] += 1
                    if ("*" in row[1][col_i]) != (ci[0] > 0):
                        audit.errors.append(f"{ctrl_tbl} {pkey} col {col_i}: star mismatch vs CI {ci}")
                audit.check(row, range(2, 10), vals)

        if "matched_w_mech" in audit.tables:
            cur_ds, cur_m = "", ""
            pkeys = ("M2_ReProjOnly_RawHead_minus_M0_PostLogit",
                     "M3_RefitOnly_NoReProj_minus_M0_PostLogit",
                     "M4_FullPre_Convex_minus_M3_RefitOnly_NoReProj",
                     "M5_FullPre_Hybrid_minus_M4_FullPre_Convex",
                     "PreGate_K9_minus_PostGate_K9")
            for row in audit.rows("matched_w_mech", r"^(UCF-290|XD-800|SH-196|$)", 9):
                if row[1][0]:
                    cur_ds, cur_m = ds_map[row[1][0].split()[0]]
                bb_key = names[row[1][1].split(" (")[0]]
                pkey = f"{bb_key}__{cur_ds}"
                d1c = s1["exp1c_matched_w_mechanism_9panels"][pkey]
                vals = [d1c["scores"]["M0_PostLogit"][cur_m]]
                for j, pk in enumerate(pkeys):
                    diff = d1c["paired"][pk][cur_m]
                    vals.append(diff["delta"])
                    col_i = 3 + j
                    audit.counts["matched_w_mech"] += 2
                    if ("*" in row[1][col_i]) != (diff["ci95"][0] > 0):
                        audit.errors.append(f"matched_w_mech {pkey}/{pk}: star mismatch vs {diff['ci95']}")
                    if (r"\dagger" in row[1][col_i]) != (diff["ci95"][1] < 0):
                        audit.errors.append(f"matched_w_mech {pkey}/{pk}: dagger mismatch vs {diff['ci95']}")
                audit.check(row, range(2, 8), vals)

        if "efficiency" in audit.tables:
            e2e = s2["part2a_e2e_timing_and_vram"]
            for row, bb_key in zip(audit.rows("efficiency", r"^(Qwen2\.5-VL|InternVL3|InternVL2\.5) ", 3),
                                   ("qwen", "internvl3", "internvl25")):
                t = e2e[bb_key]
                paren = row[1][0].split("(", 1)[1]
                audit.check((row[0], [paren, row[1][1], row[1][2]]), range(0, 3), [
                    t["early_stop_layer"], t["decode_ms_per_clip"],
                    t["e2e_clips_per_s"], t["e2e_input_fps_24f"],
                    t["time_to_first_clip_score_ms"], t["peak_vram_allocated_gb"],
                ])

        if "sh_cross_codec" in audit.tables:
            cc = s2["part2c_sh196_cross_encoding_sensitivity"]
            for row in audit.rows("sh_cross_codec", r"^(Qwen|IVL3|IVL2\.5) ", 6):
                lbl = row[1][0]
                bb_key = "qwen" if lbl.startswith("Qwen") else ("internvl25" if "2.5" in lbl else "internvl3")
                mode_key = "Orig_trained_probe" if "(Orig)" in lbl else "H264_trained_probe"
                entry = cc[bb_key][mode_key]
                diff = entry["h264_minus_orig_same_detector"]["auc"]
                vals = [
                    entry["orig_test"]["pooled_auc"],
                    entry["h264_test"]["pooled_auc"],
                    diff["delta"], *diff["ci95"],
                    entry["mean_prob_shift_normal_avi_to_h264"]["delta"],
                    entry["mean_prob_shift_abnormal_jpeg_to_h264"]["delta"],
                ]
                audit.counts["sh_cross_codec"] += 1
                if (r"\dagger" in row[1][2]) != (diff["ci95"][1] < 0):
                    audit.errors.append(f"sh_cross_codec {bb_key}/{mode_key}: dagger mismatch vs {diff['ci95']}")
                audit.check(row, range(1, 4), vals)

        if "supp_prompt_banks" in audit.tables:
            cur_ds, cur_m = "", ""
            rows_pb = [r for r in audit.tables["supp_prompt_banks"] if r[1][1] in names]
            if len(rows_pb) != 9:
                raise ValueError(f"supp_prompt_banks: found {len(rows_pb)} rows, expected 9")
            audit.table = "supp_prompt_banks"
            for row in rows_pb:
                if row[1][0] and row[1][0].split()[0] in ds_map:
                    cur_ds, cur_m = ds_map[row[1][0].split()[0]]
                bb_key = names[row[1][1]]
                pkey = f"{bb_key}__{cur_ds}"
                d1b = s1["exp1b_prompt_and_gate_9panels"][pkey]
                d2b = s2["part2b_generic_banks_9panels"][pkey]
                op = d1b["operating_point_tau99"]
                g16_v = d2b["paired"]["BankG16_16x16_minus_Visual"]["within"]
                bd_v = d1b["paired"]["BankD_ProbGate_minus_Visual"]["within"]
                vals = [
                    d1b["scores"]["Visual"][cur_m],
                    d1b["scores"]["BankA_ProbGate"][cur_m],
                    d2b["scores"]["BankG16_16x16"][cur_m],
                    d2b["scores"]["BankB_4x4"][cur_m],
                    d1b["scores"]["BankD_ProbGate"][cur_m],
                    g16_v["delta"], *g16_v["ci95"],
                    bd_v["delta"], *bd_v["ci95"],
                    op["BankA_ProbGate"]["normal_vfar"], op["BankA_ProbGate"]["anomalous_frame_recall"],
                    op["BankA_Ungated"]["normal_vfar"], op["BankA_Ungated"]["anomalous_frame_recall"],
                ]
                audit.check(row, range(2, 10), vals)

        if "supp_matched_w" in audit.tables:
            cur_ds, cur_m = "", ""
            pkeys = ("M2_ReProjOnly_RawHead_minus_M0_PostLogit",
                     "M3_RefitOnly_NoReProj_minus_M0_PostLogit",
                     "M4_FullPre_Convex_minus_M3_RefitOnly_NoReProj",
                     "M5_FullPre_Hybrid_minus_M4_FullPre_Convex",
                     "PreGate_K9_minus_PostGate_K9")
            rows_mw = [r for r in audit.tables["supp_matched_w"] if r[1][1] in names]
            if len(rows_mw) != 9:
                raise ValueError(f"supp_matched_w: found {len(rows_mw)} rows, expected 9")
            audit.table = "supp_matched_w"
            for row in rows_mw:
                if row[1][0] and row[1][0].split()[0] in ds_map:
                    cur_ds, cur_m = ds_map[row[1][0].split()[0]]
                bb_key = names[row[1][1]]
                pkey = f"{bb_key}__{cur_ds}"
                d1c = s1["exp1c_matched_w_mechanism_9panels"][pkey]
                vals = [d1c["scores"]["M0_PostLogit"][cur_m]]
                for pk in pkeys:
                    diff = d1c["paired"][pk][cur_m]
                    vals.extend([diff["delta"], *diff["ci95"]])
                audit.check(row, range(3, 9), vals)

    # Stage 3 Server-Locked MSAD verification
    msad_dir = ctrl_dir / "msad"
    if (msad_dir / "msad_evaluation.json").is_file():
        mev = load(msad_dir, "msad_evaluation")
        # Verify cryptographic zero-leakage seal chain on disk
        audit.table = "MSAD prospective seal"
        for k, fname in (("protocol_lock_sha256", "msad_protocol_lock.json"),
                         ("selection_lock_sha256", "msad_selection_lock.json"),
                         ("prediction_lock_sha256", "msad_prediction_lock.json")):
            actual = hashlib.sha256((msad_dir / fname).read_bytes()).hexdigest()
            audit.counts[audit.table] += 1
            if actual != mev[k]:
                audit.errors.append(f"MSAD seal mismatch {fname}: {actual} vs {mev[k]}")
        audit.counts[audit.table] += 1
        if not (mev["protocol_sealed_at_utc"] <= mev["prediction_sealed_at_utc"] <= mev["annotation_unsealed_at_utc"]):
            audit.errors.append("MSAD seal timestamp order violated!")

        if "msad_prospective" in audit.tables:
            tau_add = load(msad_dir, "msad_per_arm_tau99_addendum") if (msad_dir / "msad_per_arm_tau99_addendum.json").is_file() else None
            if tau_add is not None:
                audit.counts["MSAD prospective seal"] += 1
                if tau_add["prediction_lock_sha256"] != mev["prediction_lock_sha256"]:
                    audit.errors.append("MSAD per-arm tau99 addendum prediction_lock_sha256 mismatch!")
            for row in audit.rows("msad_prospective", r"^(Qwen|InternVL)", 3):
                bb_key = names[row[1][0].split(" (")[0]]
                b = mev["backbones"][bb_key]
                layer_nums = re.findall(r"L_\{(\d+)\}", row[1][0])
                audit.counts["msad_prospective"] += 1
                if not layer_nums or int(layer_nums[0]) != b["layer"]:
                    audit.errors.append(f"MSAD {bb_key}: layer {layer_nums} vs {b['layer']}")
                vals = [b["scores"][a]["within"] for a in ("HiProbe_LN", "S1", "S2", "Visual", "Full_BankD")]
                for ci_col, cmp_k in ((6, "Full_BankD_minus_HiProbe_LN"), (7, "Full_BankD_minus_S1"),
                                      (8, "Full_BankD_minus_S2"), (9, "Full_BankD_minus_Visual")):
                    d = b["paired"][cmp_k]["within"]
                    vals.extend([d["delta"], *d["ci95"]])
                    audit.counts["msad_prospective"] += 1
                    if ("*" in row[1][ci_col]) != (d["ci95"][0] > 0):
                        audit.errors.append(f"MSAD {bb_key}/{cmp_k}: star mismatch vs {d['ci95']}")
                hp_far = (tau_add["backbones"][bb_key]["per_arm_operating_point"]["HiProbe_LN"]["own_normal_video_far_pct"]
                          if tau_add is not None else b["operating_point_tau99"]["HiProbe_LN"]["normal_video_far_pct"])
                vals.extend([
                    b["scores"]["Full_BankD"]["auc"],
                    b["scores"]["Full_BankD"]["ap"],
                    b["operating_point_tau99"]["Full_BankD"]["normal_video_far_pct"],
                    hp_far,
                ])
                audit.check(row, range(1, 12), vals)

        if "supp_msad_full" in audit.tables:
            arm_order = ("HiProbe_LN", "S1", "S2", "Visual", "Full_BankD",
                         "ConstGate_BankD", "Ungated_BankD", "Full_BankB", "Full_BankG16", "Full_BankA")
            rows_m = [r for r in audit.tables["supp_msad_full"] if len(r[1]) == 8 and not r[1][1].startswith(r"\textbf{Arm}")]
            if len(rows_m) != 30:
                raise ValueError(f"supp_msad_full: found {len(rows_m)} rows, expected 30")
            audit.table = "supp_msad_full"
            cur_bb = ""
            arm_idx = 0
            for row in rows_m:
                if row[1][0] and row[1][0].split(" (")[0] in names:
                    cur_bb = names[row[1][0].split(" (")[0]]
                    arm_idx = 0
                arm = arm_order[arm_idx]
                arm_idx += 1
                b = mev["backbones"][cur_bb]
                sc = b["scores"][arm]
                op = b["operating_point_tau99"][arm]
                audit.check(row, range(2, 8), [
                    sc["within"], sc["auc"], sc["ap"], sc["nv_auc"],
                    op["normal_video_far_pct"], op["anomalous_frame_recall_pct"],
                ])

    # Verify Stage 1 fixed-head gate-order & pure re-projection addendum lock
    fh_path = ctrl_dir / "stage1_fixed_head_gate_order_addendum.json"
    if fh_path.is_file() and (ctrl_dir / f"{s1_name}.json").is_file():
        fh = load(ctrl_dir, "stage1_fixed_head_gate_order_addendum")
        audit.table = "Stage 1 fixed-head addendum"
        s1_sha = hashlib.sha256((ctrl_dir / f"{s1_name}.json").read_bytes()).hexdigest()
        audit.counts[audit.table] += 1
        if fh["stage1_controls_sha256"] != s1_sha:
            audit.errors.append("stage1_fixed_head_gate_order_addendum stage1_controls_sha256 mismatch!")

    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paper-dir", type=Path, help="Defaults to the sibling manuscript, then the published tables and prose extracts")
    parser.add_argument("--results-dir", type=Path, default=artifact_root(REPO) / "results")
    args = parser.parse_args()
    paper = args.paper_dir
    if paper is None:
        paper = REPO.parent / "manuscript"
        if not (paper / "main.tex").is_file():
            paper = REPO.parent / "paper_1_gated_lasp_vad"
        if not (paper / "main.tex").is_file():
            paper = args.results_dir / "published_tables"
    print(f"Checking {paper}")
    audit = check_paper(paper,args.results_dir)
    for table,count in audit.counts.items():
        print(f"{table}: {count} numerical comparisons")
    for error in audit.errors:
        print(error)
    count = sum(audit.counts.values())
    print(f"TOTAL: {count-len(audit.errors)}/{count} matched; DIFFERENCES: {len(audit.errors)}")
    return bool(audit.errors)


if __name__ == "__main__":
    raise SystemExit(main())

