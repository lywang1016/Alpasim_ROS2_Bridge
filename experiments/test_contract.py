"""Generated fixtures only in memory or temporary storage. Never a driving result."""
import csv
import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
import verify_release as v


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()


def csv_bytes(rows):
    out = io.StringIO()
    w = csv.DictWriter(out, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
    return out.getvalue().encode()


def case(g):
    lock, base, cols = v.reference()
    run = dict(group=g, schema=lock["schema"], status="COMPLETE", mode="SYNTHETIC",
               method=lock["groups"][g], source_manifest_sha256=v.DIGEST,
               protocol_id="SYNTHETIC_ONLY", manifest_id="TEST", bridge_commit="0" * 40,
               native_commit=lock["native_commit"], model_sdk_commit=lock["model_sdk_commit"])
    row = dict.fromkeys(cols)
    row.update(N=177, O=264, P=441, Q=0, R=0, S=0, T=0, X=440/441, AL=2, AM=1, AN=1,
               AO=1, U="未来真值" if g in "CE" else "TEST", FH=882, FI=441, FJ=101,
               FK=101, FL=102, FM=102, GK="test", GL=run["protocol_id"], GM="TEST", W="test")
    audit = {k:dict(rule="test", source="SYNTHETIC", reason="fixture") for k in cols}
    qc = dict(coverage_ok=True, official_score_ok=True, access_ok=True, cost_ok=True)
    records = [dict(group=g, scene_id=r["scene_id"], uuid=r["uuid"], revision=r["revision"],
                    attempt_id=str(i), valid=True, early_end=False, score_verified=True,
                    official_u=int(i>0), recomputed_u=int(i>0), collision=i<2, fault=i==0,
                    offroad=i==0, driver_rpc_ms=[100,102]) for i,r in enumerate(base)]
    return run, row, audit, qc, records


def zipped(data, bad_hash=False):
    run, row, audit, qc, scenes = data
    attempts = [{k:s[k] for k in ("group", "scene_id", "attempt_id")} for s in scenes]
    raw = {"run.json":dump(run), "master_row.json":dump(row), "field_audit.json":dump(audit),
           "checks.json":dump(qc), "cost.json":dump({"test":True}), "README.md":b"SYNTHETIC",
           v.MAN:(v.ROOT/v.MAN).read_bytes(), "attempts.csv":csv_bytes(attempts),
           "scenes.jsonl":b"\n".join(map(dump, scenes)) + b"\n"}
    raw["SHA256SUMS"] = "".join(f"{v.sha(b)}  {k}\n" for k,b in raw.items()).encode()
    if bad_hash:
        raw["README.md"] += b"tamper"
    data = io.BytesIO()
    with zipfile.ZipFile(data,"w",zipfile.ZIP_DEFLATED) as out:
        for k,b in raw.items():
            out.writestr(k,b)
    data.seek(0)
    return data


class TestContract(unittest.TestCase):
    def test_five_mock_plans_and_packages(self):
        lock, base, cols = v.reference()
        with tempfile.TemporaryDirectory() as root:
            for g in v.GROUPS:
                plan = Path(root)/f"{g}.csv"
                plan.write_bytes(csv_bytes([dict(r, group=g) for r in base]))
                v.check_scenes(v.as_csv(plan.read_bytes()), base, g)
                self.assertEqual((g,"SYNTHETIC"), v.verify_package(zipped(case(g)),lock,base,cols,True))

    def test_negative(self):
        ref = v.reference()
        tests = {
            "missing":lambda x:x[4].pop(),
            "duplicate":lambda x:x[4].__setitem__(440,x[4][0]),
            "wrong revision":lambda x:x[4][0].update(revision="26.01"),
            "wrong group":lambda x:x[4][0].update(group="A"),
            "missing column":lambda x:x[1].pop("AM"),
            "null as safe":lambda x:x[4][0].update(collision=None),
            "partial":lambda x:x[0].update(status="PARTIAL"),
            "approval":lambda x:x[1].update(EY="通过"),
            "wrong union":lambda x:x[1].update(AO=2),
            "wrong U":lambda x:x[1].update(X=1),
            "wrong latency":lambda x:x[1].update(FI=882),
            "unresolved":lambda x:x[1].update(T=1),
            "null no reason":lambda x:x[2]["V"].pop("reason"),
            "asset":lambda x:x[4][0].update(uuid="wrong"),
            "U mismatch":lambda x:x[4][0].update(recomputed_u=1),
            "permission":lambda x:x[3].update(access_ok=False),
        }
        for label,mutate in tests.items():
            with self.subTest(label), self.assertRaises(ValueError):
                data=case("D")
                mutate(data)
                v.verify_package(zipped(data),*ref,synthetic=True)
        print(f"Rejected {len(tests)} inconsistent fixtures")

    def test_synthetic_not_formal(self):
        with self.assertRaisesRegex(ValueError,"wrong mode"):
            v.verify_package(zipped(case("B")), *v.reference())

    def test_digest(self):
        with self.assertRaisesRegex(ValueError,"bad SHA256"):
            v.verify_package(zipped(case("C"),True), *v.reference(),synthetic=True)


if __name__=="__main__":
    unittest.main(verbosity=2)
