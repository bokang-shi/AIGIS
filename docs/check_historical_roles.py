"""Verify the arithmetic of the aggregate historical H supplements.

Run with Python 3.10+ without private assets or optional packages. This verifies
reported counts, pooled estimates and shared references. It cannot regenerate
individual predictions, refit models or check the original assay annotations.
"""
import json
from math import fsum, isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIZES = (4581, 4582, 4580, 4580)
ADDITIVE = ("n", "positive_n", "mixed_n", "covered", "active1", "active10", "weak1", "weak10")
DENOMINATOR = {"map10": "positive_n", "hit1": "positive_n", "recall": "positive_n",
               "preference": "mixed_n"}
COMMON = {
    "related__W_complete__companions": "h_independent",
    "adaptive_atom__W_complete__companions": "h_joint",
    "archive_ind_full": "balanced__independent",
    "kernel_joint": "kernel_joint",
    "agreement_joint": "agreement_joint",
}


def read(name):
    return json.loads((ROOT / f"historical-{name}.json").read_bytes())


def equal(expected, actual):
    if not isclose(expected, actual, abs_tol=1e-11, rel_tol=1e-12):
        raise ValueError(f"Expected {expected}, found {actual}")


def pooled(whole, parts):
    for key in ADDITIVE:
        assert sum(row[key] for row in parts) == whole[key]
    for metric, count in DENOMINATOR.items():
        total = fsum(row[metric] * row[count] for row in parts if row[count])
        equal(total / whole[count], whole[metric])
    equal(whole["active1"] / whole["positive_n"], whole["hit1"])
    assert whole["active1"] <= whole["covered"] <= whole["positive_n"] <= whole["n"]
    assert whole["active10"] >= whole["covered"]
    assert whole["weak1"] <= whole["weak10"]
    assert whole["active1"] + whole["weak1"] <= whole["n"]


def verify_metrics(a, b):
    assert a["schema"] == "technical-h-roles-v1"
    assert b["schema"] == "community-transfer-summary-v1"
    scope = a["scope"]
    assert scope == b["counts"]
    assert scope["blocked_original_count"] == 1
    assert scope["query_count"] == sum(SIZES[i] for i in b["roles"])
    roles = [f"role_{i}" for i in b["roles"]]
    for left, right in COMMON.items():
        assert a["metrics"][left] == b["metrics"][right]
        assert a["order_sha256"][left] == b["order_digests"][right]
    for doc, grouped in ((a, a["by_group"]), (b, b["strata"])):
        for method, row in doc["metrics"].items():
            assert row["n"] == scope["query_count"]
            assert (row["positive_n"], row["mixed_n"]) == (scope["positive"], scope["mixed"])
            assert row["active10"] <= scope["assay_active"]
            assert row["weak10"] <= scope["assay_weak"]
            if method in grouped[roles[0]]:
                pooled(row, [grouped[k][method] for k in roles])
                pooled(row, [grouped[k][method] for k in ("remote", "intermediate", "close")])
    for rows in a["by_group"].values():
        for row in rows.values():
            equal(row["map10"] + fsum(row["gaps"].values()), 1)
    for name, pair in a["pairwise"].items():
        left, right = (a["metrics"][x] for x in name.split("=>"))
        for metric in (*ADDITIVE[3:], *DENOMINATOR):
            equal(right[metric] - left[metric], pair["all"][metric])
        equal(pair["all"]["map10"], pair["paired_map"]["delta"])
    for pair in b["comparisons"].values():
        for key, rows in (("paired", b["metrics"]),
                          ("outside_group7", b["strata"]["outside_group7"])):
            left, right = rows[pair["left"]], rows[pair["right"]]
            for metric, stats in pair[key].items():
                assert stats["n"] == left[DENOMINATOR.get(metric, "n")]
                equal(right[metric] - left[metric], stats["delta"])
                assert stats["lower"] <= stats["delta"] <= stats["upper"]
    for variant in ("h_average", "h_biological", "h_community"):
        for field in ("active1", "weak1"):
            assert b["metrics"][variant][field] == b["metrics"]["h_joint"][field]
    records = zip(b["roles"], a["private_forecast_sources"], b["evidence"],
                  b["verification"], strict=True)
    for role, source, evidence, check in records:
        assert source["role"] == evidence["role"] == check["role"] == role
        assert SIZES[role] == source["n"] == check["rows"]
        assert source["source_digest"] == evidence["source_h"]
        assert "Windows RTX 5080" in source["encoder_platform"]
        assert check["tests"]["singleton_count"] > 0 and not check["tests"]["differences"]


def verify_context(trial, earlier):
    assert trial["omitted_role"] == 3 and trial["replaced_block"] == 13
    assert trial["resident_replay_match"] and not trial["labels"]
    assert trial["rows"] == SIZES[3]
    table = trial["order_counts"]
    for key, name in (("native", "H native"), ("initial", "H registered"),
                      ("admitted", "H admitted")):
        counts = earlier["totals"][name]["total"]
        exposed = table[key]["exposed"]
        for field in ("n", "sets", "orders", "slots"):
            assert counts[field] == exposed[field]
        assert counts["leader"] == exposed["leaders"]
    block = trial["neighbour_audit"]["block"]
    partitions = [block[name] for name in ("both", "only12", "only22", "neither")]
    assert sum(row["n"] for row in partitions) == SIZES[3] - 160
    for key, counts in table.items():
        other = counts["surrounding"]
        if key.startswith("adaptive"):
            rule = "adaptive" if key == "adaptive" else "specialist"
            for field in ("leaders", "orders", "sets", "slots"):
                assert sum(row[rule][field] for row in partitions) == other[field]
        else:
            assert other["slots"] == 0


def verify_backend(x):
    assert x["schema"] == "technical-h-platform-pairs-v1"
    assert not x["labels"] and not x["primary"]
    assert x["assembly_decision_sha256"] in (ROOT / "historical-roles.md").read_text(encoding="utf8")
    for part in (x["screen"], x["through_acquisition"]):
        assert part["by_role"].keys() == part["included"].keys()
        for k, blocks in part["included"].items():
            assert blocks == sorted(set(blocks)) and 0 <= min(blocks) <= max(blocks) < 29
            role = part["by_role"][k]
            assert len(blocks) == role["blocks"]
            length = SIZES[int(k)]
            assert role["n"] == sum(min(length - 160 * i, 160) for i in blocks)
        rows = list(part["by_role"].values())
        total = part["aggregate"]
        for key in ("n", "blocks", "changed_preliminary_sets"):
            assert sum(row[key] for row in rows) == total[key]
        for key, value in total["proposal_pairs"].items():
            assert value == sum(row["proposal_pairs"][key] for row in rows)
        for rule, summary in total["order_counts"].items():
            assert summary["total"]["n"] == total["n"]
            assert summary["different"]["n"] == total["changed_preliminary_sets"]
            for field, value in summary["total"].items():
                assert value == sum(row["order_counts"][rule]["total"][field] for row in rows)
                assert value == summary["same"][field] + summary["different"][field]
            for counts in summary.values():
                assert 0 <= counts["sets"] <= counts["orders"] <= counts["n"]
                assert 0 <= counts["leader"] <= counts["orders"] <= counts["slots"]
    subset = x["through_acquisition"]
    assert set(subset["included"]) == {"2"}
    assert set(subset["included"]["2"]) <= set(x["screen"]["included"]["2"])
    if x["screen"]["included"]["2"] == subset["included"]["2"]:
        for rule in ("general", "broad"):
            source = x["screen"]["by_role"]["2"]["order_counts"]
            assert source[rule] == subset["aggregate"]["order_counts"][rule]
    if "encoder_timing" in x:
        calls = x["encoder_timing"]
        assert calls["role"] == 2
        assert calls["queries"] == x["screen"]["by_role"]["2"]["n"] == SIZES[2]
        assert calls["blocks"] == len(x["screen"]["included"]["2"]) == 29
        for label in ("linux", "windows"):
            summary = calls[label]
            assert 1 <= summary["processes"] <= calls["blocks"]
            assert 0 < summary["peak_bytes"] < 64 * 2**30
            equal(calls["queries"] / summary["seconds"], summary["rows_per_second"])
    verify_context(x["perturbation"], read("backend-block"))


def verify_whole_role(x, community):
    expected = {"independent", "joint", "community", "biological", "average"}
    a, b = x["issue"], x["assessment"]
    assert a["n"] == SIZES[2] and a["role"] == b["role"] == 2
    assert not a["labels"] and b["order_check"] == x["issue_sha256"]
    assert b["comparison"] == a["comparison"] == "Linux minus Windows"
    assert b["primary"] == "windows" and b["sensitivity"] == "linux"
    assert set(a["counts"]) == set(b["result"]) == expected
    for route, key in (("independent", "related__W_complete__companions"),
                       ("joint", "adaptive_atom__W_complete__companions")):
        assert a["counts"][route] == x["trace"]["counts"][key]
    z = x["aligned"]
    assert not z["labels"] and z["receipt"] == x["trace"]["source_sha256"]
    assert z["total_queries"] == a["n"]
    shared = z["unique_pairs"]["both"]
    for part, width in (("profiles", 7), ("heads", 8), ("utility", 1)):
        item = z["matched"][part]
        assert item["total_fields"] == width * shared
        assert item["affected_queries"] <= item["affected_pairs"] <= shared
        assert item["affected_pairs"] <= item["affected_fields"] <= width * item["affected_pairs"]
    for part in ("profiles", "heads"):
        assert z["matched"][part]["affected_fields"] == 0
    table = z["orders"]
    for label, record in table["all"].items():
        assert record == x["trace"]["counts"][label]
        for keys in (("same_72_order", "reordered_72_only", "changed_72_members"),
                     ("same_independent", "changed_independent")):
            for k, v in record.items():
                assert v == sum(table[part][label][k] for part in keys)
    assert table["same_independent"]["related__W_complete__companions"]["orders"] == 0
    for name in expected:
        stats, row = a["counts"][name], b["result"][name]
        assert 0 <= stats["leader"] <= stats["orders"] <= stats["n"] == SIZES[2]
        assert 0 <= stats["sets"] <= stats["replaced"] <= stats["slots"] <= 10 * stats["n"]
        assert stats["sets"] + stats["same_set_order"] == stats["orders"]
        left, right = row["windows"], row["linux"]
        assert left == community["strata"]["role_2"]["h_" + name]
        assert abs(left["active10"] - right["active10"]) <= stats["replaced"]
        assert abs(left["weak10"] - right["weak10"]) <= stats["replaced"]
        for key in ("n", "positive_n", "mixed_n", "groups"):
            assert left[key] == right[key]
        for side in ("windows", "linux"):
            view = row[side]
            equal(view["active1"] / view["positive_n"], view["hit1"])
            assert view["active1"] <= view["active10"] <= b["counts"]["assay_active"]
            assert view["weak1"] <= view["weak10"] <= b["counts"]["assay_weak"]
        for key in ("active1", "weak1"):
            assert abs(left[key] - right[key]) <= stats["leader"]
        for key, evidence in row["paired"].items():
            equal(right[key] - left[key], evidence["delta"])
            assert evidence["lower"] <= evidence["delta"] <= evidence["upper"]
            assert evidence["n"] == left[DENOMINATOR.get(key, "n")]


def main():
    if not __debug__:
        raise RuntimeError("Run this checker without Python optimisation flags.")
    a = read("roles")
    b = read("community")
    x = read("backends")
    assert a["scope"]["all_roles"] and b["complete"]
    assert b["roles"] == a["scope"]["roles"] == list(range(4))
    assert a["scope"]["eligible_master"] == sum(SIZES)
    verify_metrics(a, b)
    verify_backend(x)
    if "whole_role" in x:
        whole = x["whole_role"]
        verify_whole_role(whole, b)
        trace = whole["trace"]
        assert trace["earlier"] == x["parent_sha256"]
        paired = x["through_acquisition"]["aggregate"]["order_counts"]
        for key, name in (("native", "registered_dominance_native"),
                          ("initial", "registered_dominance"),
                          ("admitted", "registered_dominance_admitted")):
            for field, value in paired[name]["total"].items():
                assert trace["counts"][key][field] == value
    print(f'Checked aggregate arithmetic for {sum(SIZES):,} queries in four roles.')
    print(f'Compared {x["screen"]["aggregate"]["n"]:,} matched encoder requests and '
          f'{x["through_acquisition"]["aggregate"]["n"]:,} CPU traces.')
    print("No individual records or private models were opened.")


if __name__ == "__main__":
    main()
