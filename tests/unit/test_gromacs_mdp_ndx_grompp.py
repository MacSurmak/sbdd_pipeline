"""Combat-grade zero-skip unit tests for sbdd.engines.gromacs (mdp, ndx_posre, grompp)."""

from __future__ import annotations

from collections.abc import Iterator
import io
import json
from pathlib import Path
import re
import subprocess
import types
from typing import Final
import pytest
from rich.console import Console

from sbdd.engines.gromacs import grompp, mdp, ndx_posre

_MDP_ASSETS_DIR: Final[Path] = (
    Path(__file__).resolve().parents[2] / "sbdd" / "assets" / "mdp"
)
_EXPECTED_SOLVENT_PROD_STEPS: Final[int] = 2_500_000
_NSTCALC_ENERGY: Final[int] = 20
_DRY_COMPLEX_ATOMS: Final[int] = 9
_TOTAL_SYSTEM_ATOMS: Final[int] = 17
_EXPECTED_PROT_LIG_COUNT: Final[int] = 12
_EXPECTED_SOL_ION_COUNT: Final[int] = 5


def test_mdp_protocol_solvent_and_membrane_invariants(tmp_path: Path) -> None:
    solv_dir = tmp_path / "solvent"
    mdp.generate_mdp_protocol(
        templates_dir=_MDP_ASSETS_DIR,
        outdir=solv_dir,
        is_membrane=False,
        temperature=310.15,
        chunk_ns=10.0,
        dt_ps="0.004",
        nstlist=40,
        verlet_buffer_tol="0.005",
        tau_t="1.0",
        compressibility_val="4.5e-5",
        tau_p="5.0",
        disp_corr_val="EnerPres",
        lincs_order=6,
        lincs_iter=2,
        restraint_forces=[100, 1000, 500],
        prod_restraints_fc="",
    )

    playlist = (solv_dir / "protocol.txt").read_text(encoding="utf-8").splitlines()
    assert playlist == [
        "minim,em_steep.mdp",
        "minim,em_lincs.mdp",
        "eq,nvt_heat.mdp",
        "eq,nvt_therm.mdp",
        "eq,npt_posres_1000.mdp",
        "eq,npt_posres_500.mdp",
        "eq,npt_posres_100.mdp",
        "eq,npt_free_2fs.mdp",
        "eq,npt_equil.mdp",
    ]
    for mdp_file in solv_dir.glob("*.mdp"):
        content = mdp_file.read_text(encoding="utf-8")
        assert not re.search(r"\{[A-Z0-9_]+\}", content), (
            f"Unexpanded placeholder in {mdp_file.name}"
        )

    assert "-DPOSRES_1000 -DPOSRES_LIG_1000" in (
        solv_dir / "npt_posres_1000.mdp"
    ).read_text(encoding="utf-8")
    assert "-DPOSRES_BB_100 -DPOSRES_LIG_100" in (
        solv_dir / "npt_posres_100.mdp"
    ).read_text(encoding="utf-8")

    prod_text = (solv_dir / "prod.mdp").read_text(encoding="utf-8")
    assert f"nsteps                   = {_EXPECTED_SOLVENT_PROD_STEPS}" in prod_text
    assert "DispCorr                 = EnerPres" in prod_text
    assert "pcoupltype               = isotropic" in prod_text
    assert "tc-grps                  = PROT_LIG SOL_ION" in prod_text
    m_nste = re.search(r"(?m)^nstenergy\s*=\s*(\d+)", prod_text)
    assert m_nste is not None
    assert int(m_nste.group(1)) % _NSTCALC_ENERGY == 0

    mem_dir = tmp_path / "membrane"
    mdp.generate_mdp_protocol(
        templates_dir=_MDP_ASSETS_DIR,
        outdir=mem_dir,
        is_membrane=True,
        temperature=310.15,
        chunk_ns=5.0,
        dt_ps="0.004",
        nstlist=40,
        verlet_buffer_tol="0.005",
        tau_t="1.0",
        compressibility_val="4.5e-5",
        tau_p="5.0",
        disp_corr_val="no",
        lincs_order=6,
        lincs_iter=2,
        restraint_forces=[1000, 250],
        prod_restraints_fc="50",
    )
    mem_prod = (mem_dir / "prod.mdp").read_text(encoding="utf-8")
    assert "DispCorr                 = no" in mem_prod
    assert "pcoupltype               = semiisotropic" in mem_prod
    assert "ref-p                    = 1.0 1.0" in mem_prod
    assert "compressibility          = 4.5e-5 4.5e-5" in mem_prod
    assert "define                   = -DPOSRES_PROD_50" in mem_prod
    assert "refcoord-scaling         = com" in mem_prod
    assert "nsteps                   = 100000" in (mem_dir / "nvt_therm.mdp").read_text(
        encoding="utf-8"
    )
    assert "nsteps                   = 125000" in (
        mem_dir / "npt_free_2fs.mdp"
    ).read_text(encoding="utf-8")


def test_mdp_protocol_fail_fast(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="restraint_forces cannot be empty"):
        mdp.generate_mdp_protocol(
            templates_dir=_MDP_ASSETS_DIR,
            outdir=tmp_path / "bad_fc",
            is_membrane=False,
            temperature=300.0,
            chunk_ns=1.0,
            dt_ps="0.002",
            nstlist=20,
            verlet_buffer_tol="0.005",
            tau_t="1.0",
            compressibility_val="4.5e-5",
            tau_p="5.0",
            disp_corr_val="EnerPres",
            lincs_order=4,
            lincs_iter=1,
            restraint_forces=[],
            prod_restraints_fc="",
        )

    with pytest.raises(ValueError, match="nstlist must be a positive integer"):
        mdp.generate_mdp_protocol(
            templates_dir=_MDP_ASSETS_DIR,
            outdir=tmp_path / "bad_nstlist",
            is_membrane=False,
            temperature=300.0,
            chunk_ns=1.0,
            dt_ps="0.002",
            nstlist=0,
            verlet_buffer_tol="0.005",
            tau_t="1.0",
            compressibility_val="4.5e-5",
            tau_p="5.0",
            disp_corr_val="EnerPres",
            lincs_order=4,
            lincs_iter=1,
            restraint_forces=[1000],
            prod_restraints_fc="",
        )


def _write_sample_topol(top_path: Path) -> None:
    top_path.write_text(
        """[ moleculetype ]
PROT 3
[ atoms ]
1 N 1 ALA N 1 -0.4 14.007
2 CA 1 ALA CA 2 0.1 12.011
3 H 1 ALA H 3 0.3 1.008
4 C 2 GLY C 4 0.5 12.011
5 CA 2 GLY CA 5 0.1 12.011

[ moleculetype ]
LIG 3
[ atoms ]
1 c 1 LIG C1 1 0.0 12.011
2 o 1 LIG O1 2 -0.2 15.999
3 h 1 LIG H1 3 0.2 1.008

[ moleculetype ]
ZN 3
[ atoms ]
1 ZN 1 ZN ZN 1 2.0 65.38

[ moleculetype ]
POPC 3
[ atoms ]
1 P 1 POP P1 1 0.0 30.974
2 C 1 POP C1 2 0.0 12.011
3 H 1 POP H1 3 0.0 1.008

[ moleculetype ]
OPC 3
[ atoms ]
1 OW 1 WAT O 1 0.0 15.999
2 HW 1 WAT H1 2 0.679 1.008
3 HW 1 WAT H2 3 0.679 1.008
4 EP 1 WAT EPW 4 -1.358 0.0

[ moleculetype ]
K 3
[ atoms ]
1 K 1 K K 1 1.0 39.098

[ system ]
TestSystem

[ molecules ]
PROT 1
LIG 1
ZN 1
POPC 1
OPC 1
K 1
""",
        encoding="utf-8",
    )


def test_ndx_thermostat_groups_posre_and_complex(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    top_path = tmp_path / "topol.top"
    _write_sample_topol(top_path)

    ndx_path = tmp_path / "index.ndx"
    with open(ndx_path, "w", encoding="utf-8") as fh:
        ndx_posre.write_ndx_group(
            fh, "System", list(range(1, _TOTAL_SYSTEM_ATOMS + 1))
        )

    ndx_posre.add_thermostat_groups_topological(
        ndx_path=ndx_path,
        top_file=top_path,
        n_dry_atoms=_DRY_COMPLEX_ATOMS,
    )
    groups = ndx_posre.parse_ndx(ndx_path)
    assert len(groups["PROT_LIG"]) == _EXPECTED_PROT_LIG_COUNT
    assert len(groups["SOL_ION"]) == _EXPECTED_SOL_ION_COUNT
    assert groups["PROT_LIG"] == list(range(1, 13))
    assert groups["SOL_ION"] == list(range(13, 18))

    ndx_posre.generate_posre(
        top_file=top_path,
        n_dry_atoms=_DRY_COMPLEX_ATOMS,
        forces_str="1000, 250",
        prod_group="C-alpha",
        prod_fc=50,
    )
    updated_top = top_path.read_text(encoding="utf-8")
    assert '#ifdef POSRES_1000\n#include "posre_PROT_1000.itp"\n#endif' in updated_top
    assert '#ifdef POSRES\n#include "posre_PROT_1000.itp"\n#endif' in updated_top
    assert '#ifdef POSRES_BB_250\n#include "posre_bb_PROT_250.itp"\n#endif' in updated_top
    assert '#ifdef POSRES_PROD_50\n#include "posre_prod_PROT_50.itp"\n#endif' in updated_top
    assert '#ifdef POSRES_LIG_1000\n#include "posre_LIG_1000.itp"\n#endif' in updated_top
    assert "posre_POPC_" not in updated_top
    assert "posre_ZN_" not in updated_top
    assert "posre_OPC_" not in updated_top

    prod_itp = (tmp_path / "posre_prod_PROT_50.itp").read_text(encoding="utf-8")
    assert "     2     1      50      50      50" in prod_itp
    assert "     5     1      50      50      50" in prod_itp

    dry_prmtop = tmp_path / "complex_dry.prmtop"
    dry_prmtop.write_text("PRMTOP\n", encoding="utf-8")
    fake_pmd = types.SimpleNamespace(
        load_file=lambda _p: types.SimpleNamespace(atoms=list(range(_DRY_COMPLEX_ATOMS)))
    )
    monkeypatch.setattr(ndx_posre.importlib, "import_module", lambda _name: fake_pmd)
    ndx_posre.ensure_complex_ndx_group(ndx_path=ndx_path, dry_top_path=dry_prmtop)
    assert ndx_posre.parse_ndx(ndx_path)["COMPLEX"] == list(
        range(1, _DRY_COMPLEX_ATOMS + 1)
    )


def test_add_mmpbsa_groups_with_lazy_mda(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ndx_path = tmp_path / "clean.ndx"
    ndx_path.write_text("[ System ]\n1 2 3\n", encoding="utf-8")
    pdb_path = tmp_path / "dry.pdb"
    pdb_path.write_text("END\n", encoding="utf-8")

    class _AtomGroup:
        def __init__(self, indices: list[int]) -> None:
            self._atoms = [types.SimpleNamespace(index=i) for i in indices]

        def __len__(self) -> int:
            return len(self._atoms)

        def __iter__(self) -> Iterator[types.SimpleNamespace]:
            return iter(self._atoms)

        def __sub__(self, other: _AtomGroup) -> _AtomGroup:
            other_ids = {a.index for a in other._atoms}
            return _AtomGroup([a.index for a in self._atoms if a.index not in other_ids])

    class _FakeUniverse:
        def __init__(self, _pdb: str) -> None:
            self.atoms = _AtomGroup([0, 1, 2])

        def select_atoms(self, query: str) -> _AtomGroup:
            return _AtomGroup([2]) if query == "resname LIG" else _AtomGroup([])

    fake_mda = types.SimpleNamespace(Universe=_FakeUniverse)
    monkeypatch.setattr(ndx_posre.importlib, "import_module", lambda _name: fake_mda)

    ndx_posre.add_mmpbsa_groups(ndx_path=ndx_path, pdb_path=pdb_path, ligand_name="lig")
    groups = ndx_posre.parse_ndx(ndx_path)
    assert groups["MMPBSA_LIG"] == [3]
    assert groups["MMPBSA_REC"] == [1, 2]

    with pytest.raises(ValueError, match="not found"):
        ndx_posre.add_mmpbsa_groups(
            ndx_path=ndx_path, pdb_path=pdb_path, ligand_name="MISSING"
        )


def test_grompp_maxwarn_diagnostics_and_audited_runner(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert grompp.parse_maxwarn_spec(None, {"sys1"}) == {}
    assert grompp.parse_maxwarn_spec("1", {"sys1", "sys2"}) == {
        "sys1": 1,
        "sys2": 1,
    }
    assert grompp.parse_maxwarn_spec("1, sys2=2", {"sys1", "sys2"}) == {
        "sys1": 1,
        "sys2": 2,
    }
    assert grompp.parse_maxwarn_spec("sys1=2, sys2=0", {"sys1", "sys2"}) == {
        "sys1": 2,
        "sys2": 0,
    }
    with pytest.raises(ValueError, match="Duplicate global integer"):
        grompp.parse_maxwarn_spec("1,2", {"sys1"})
    with pytest.raises(ValueError, match="non-negative integer"):
        grompp.parse_maxwarn_spec("-1", {"sys1"})
    with pytest.raises(ValueError, match="non-negative integer"):
        grompp.parse_maxwarn_spec("abc", {"sys1"})
    with pytest.raises(ValueError, match="Unknown system"):
        grompp.parse_maxwarn_spec("ghost=1", {"sys1"})
    with pytest.raises(ValueError, match="Duplicate system"):
        grompp.parse_maxwarn_spec("sys1=1,sys1=2", {"sys1"})
    with pytest.raises(ValueError, match="non-negative integer"):
        grompp.parse_maxwarn_spec("sys1=-1", {"sys1"})

    sample_out = (
        "WARNING 1 [file topol.top, line 10]:\n"
        "  Test warning body\n"
        "\n"
        "NOTE 1 [file prod.mdp]:\n"
        "  Test note body\n"
        "---\n"
    )
    warnings, notes = grompp.parse_grompp_diagnostics(sample_out)
    assert len(warnings) == 1 and "Test warning body" in warnings[0]
    assert len(notes) == 1 and "Test note body" in notes[0]

    audit_path = tmp_path / "grompp_audit.jsonl"

    def _fake_subprocess_run(
        cmd: list[str],
        *,
        cwd: Path | None = None,
        capture_output: bool,
        text: bool,
        env: dict[str, str],
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        _ = (cwd, capture_output, text, env, timeout, check)
        return subprocess.CompletedProcess(
            args=cmd, returncode=0, stdout="", stderr=sample_out
        )

    monkeypatch.setattr(grompp.subprocess, "run", _fake_subprocess_run)
    res = grompp.run_grompp_audited(
        cmd_without_maxwarn=["gmx", "grompp", "-f", "prod.mdp"],
        sys_name="sys1",
        stage="prod",
        maxwarn=1,
        audit_jsonl_path=audit_path,
        timeout_s=120,
    )
    assert res.returncode == 0
    assert res.args[-2:] == ["-maxwarn", "1"]
    rec = json.loads(audit_path.read_text(encoding="utf-8").strip())
    assert rec["sys_name"] == "sys1"
    assert rec["maxwarn"] == 1
    assert len(rec["warnings"]) == 1
    assert len(rec["notes"]) == 1

    buf = io.StringIO()
    console = Console(file=buf, force_terminal=False, width=120)
    grompp.print_grompp_audit_jsonl(audit_path, console)
    rendered = buf.getvalue()
    assert "GROMPP Diagnostics Audit" in rendered
    assert "SKIPPED via maxwarn=1" in rendered
    assert "sys1 [prod]" in rendered
    assert "Test warning body" in rendered
    assert "Test note body" in rendered

    buf_warn_only = io.StringIO()
    console_warn_only = Console(file=buf_warn_only, force_terminal=False, width=120)
    grompp.print_grompp_audit_jsonl(audit_path, console_warn_only, warnings_only=True)
    rendered_warn = buf_warn_only.getvalue()
    assert "GROMPP Warnings Audit" in rendered_warn
    assert "SKIPPED via maxwarn=1" in rendered_warn
    assert "Test warning body" in rendered_warn
    assert "Test note body" not in rendered_warn

    def _fake_subprocess_fail(
        cmd: list[str],
        *,
        cwd: Path | None = None,
        capture_output: bool,
        text: bool,
        env: dict[str, str],
        timeout: int,
        check: bool,
    ) -> subprocess.CompletedProcess[str]:
        _ = (cwd, capture_output, text, env, timeout, check)
        return subprocess.CompletedProcess(
            args=cmd, returncode=1, stdout="", stderr="WARNING 1:\n  fatal\n"
        )

    monkeypatch.setattr(grompp.subprocess, "run", _fake_subprocess_fail)
    with pytest.raises(RuntimeError, match="failed with exit code 1"):
        grompp.run_grompp_audited(
            cmd_without_maxwarn=["gmx", "grompp"],
            sys_name="sys1",
            stage="em",
            maxwarn=0,
            audit_jsonl_path=audit_path,
            timeout_s=120,
        )


def test_ndx_posre_cli_accepts_gmx_bin_space_forces_and_float_prod_fc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies md_setup worker -> ndx_posre CLI contract (--gmx_bin, space-separated --forces, float --prod_fc)."""
    monkeypatch.chdir(tmp_path)
    gro_path = tmp_path / "step3_input.gro"
    gro_path.write_text("dummy gro\n0\n   1.0 1.0 1.0\n", encoding="utf-8")
    dry_prmtop = tmp_path / "complex_dry.prmtop"
    dry_prmtop.write_text("dummy prmtop\n", encoding="utf-8")
    top_path = tmp_path / "topol.top"
    top_path.write_text(
        "[ moleculetype ]\n"
        "Protein_A 3\n"
        "[ atoms ]\n"
        "1 N 1 ALA N 1 0.0 14.01\n"
        "2 CA 1 ALA CA 2 0.0 12.01\n"
        "3 C 1 ALA C 3 0.0 12.01\n"
        "4 N 2 GLY N 4 0.0 14.01\n"
        "5 CA 2 GLY CA 5 0.0 12.01\n"
        "[ moleculetype ]\n"
        "SOL 3\n"
        "[ atoms ]\n"
        "1 OW 1 SOL OW 1 0.0 15.999\n"
        "2 HW1 1 SOL HW1 2 0.0 1.008\n"
        "3 HW2 1 SOL HW2 3 0.0 1.008\n"
        "[ system ]\n"
        "Test\n"
        "[ molecules ]\n"
        "Protein_A 1\n"
        "SOL 1\n",
        encoding="utf-8",
    )

    captured_argv: list[tuple[str, ...]] = []

    class _FakeRunner:
        def run(
            self,
            spec: ndx_posre.CommandSpec,
            *,
            cwd: Path,
            stdin_text: str | None = None,
        ) -> None:
            del stdin_text
            captured_argv.append(spec.argv)
            with open(cwd / "index.ndx", "w", encoding="utf-8") as handle:
                ndx_posre.write_ndx_group(handle, "System", list(range(1, 9)))

    monkeypatch.setattr(ndx_posre, "count_dry_top_atoms", lambda _p: 5)
    monkeypatch.setattr(ndx_posre, "ProcessRunner", _FakeRunner)
    monkeypatch.setattr(
        "sys.argv",
        [
            "ndx_posre",
            "--input_gro",
            str(gro_path),
            "--topol",
            str(top_path),
            "--dry_prmtop",
            str(dry_prmtop),
            "--forces",
            "1000 500 250 100 50 10",
            "--gmx_bin",
            "/opt/containers/bin/gmx",
            "--prod_fc",
            "50.0",
            "--prod_group",
            "C-alpha",
        ],
    )

    ndx_posre.main()

    assert captured_argv == [
        ("/opt/containers/bin/gmx", "make_ndx", "-f", str(gro_path), "-o", "index.ndx")
    ]
    groups = ndx_posre.parse_ndx(tmp_path / "index.ndx")
    assert groups["PROT_LIG"] == [1, 2, 3, 4, 5]
    assert groups["SOL_ION"] == [6, 7, 8]
    for fc in (1000, 500, 250, 100, 50, 10):
        assert (tmp_path / f"posre_Protein_A_{fc}.itp").is_file()
        assert (tmp_path / f"posre_bb_Protein_A_{fc}.itp").is_file()
    assert (tmp_path / "posre_prod_Protein_A_50.itp").is_file()
