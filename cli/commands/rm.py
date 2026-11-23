"""
File: cli/commands/rm.py
Description: CLI handler to remove items from the clean 3NF database with cascade deletion.
"""

from pathlib import Path
import shutil
from typing import Final
from rich.console import Console
from core.db import (
    ClusteringRun,
    DockedPose,
    DockingRun,
    EpikRun,
    Library,
    Pose,
    ReceptorFrame,
    Substance,
    SubstanceState,
    System,
    Target,
    Trajectory,
    get_session,
)

console: Final[Console] = Console()


def remove_library_substances() -> None:
    """
    Removes all screening `Library` records and all non-structural `Substance` records
    (substances not linked to any structural `Pose`), their physical directories under
    `substances/<inchikey>`, any matrix `DockingRun`s, and orphaned raw microstates.
    Strictly preserves crystal/medoid receptors, native ligands, ready ORCA states, and MD Systems.
    """
    session = get_session()
    cwd = Path.cwd()

    matrix_runs = session.query(DockingRun).filter_by(mode="matrix").all()
    for dr in matrix_runs:
        session.delete(dr)
    session.flush()

    all_libs = session.query(Library).all()
    for lib_obj in all_libs:
        session.delete(lib_obj)
    session.flush()

    structural_sub_ids_q = (
        session.query(SubstanceState.substance_id)
        .join(Pose, Pose.substance_state_id == SubstanceState.id)
        .distinct()
    )
    lib_subs = (
        session.query(Substance)
        .filter(~Substance.id.in_(structural_sub_ids_q))
        .all()
    )
    dirs_to_remove: list[Path] = []
    removed_subs = 0
    for sub in lib_subs:
        dirs_to_remove.append(cwd / "substances" / sub.inchikey)
        session.delete(sub)
        removed_subs += 1
    session.flush()

    for dp in session.query(DockedPose).all():
        st = dp.substance_state
        if st and st.state == "raw":
            dp.substance_state_id = None
    session.flush()

    pruned_states = 0
    for st in session.query(SubstanceState).filter_by(state="raw").all():
        if len(st.poses) == 0 and len(st.docked_poses) == 0:
            session.delete(st)
            pruned_states += 1

    session.commit()
    session.close()

    for sub_dir in dirs_to_remove:
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
    console.print(
        f"[bold green]✓ Removed {len(all_libs)} library tag(s), {removed_subs} library substance(s), "
        f"{len(matrix_runs)} matrix DockingRun(s), and {pruned_states} orphaned raw microstate(s). "
        f"Crystal systems and ORCA caches preserved![/bold green]"
    )


def remove_entity(name: str) -> None:
    session = get_session()
    deleted = False

    target = session.query(Target).filter_by(name=name).first()
    if target:
        session.delete(target)
        console.print(
            f"[bold green]✓ Deleted Target '{name}' and all associated frames/systems (CASCADE).[/bold green]"
        )
        deleted = True

    if not deleted:
        sys_obj = session.query(System).filter_by(name=name).first()
        if sys_obj:
            session.delete(sys_obj)
            console.print(
                f"[bold green]✓ Deleted System '{name}' and all associated trajectories.[/bold green]"
            )
            deleted = True

    if not deleted:
        frame = session.query(ReceptorFrame).filter_by(name=name).first()
        if frame:
            session.delete(frame)
            console.print(
                f"[bold green]✓ Deleted ReceptorFrame '{name}' and associated poses/systems.[/bold green]"
            )
            deleted = True

    if not deleted:
        pose = session.query(Pose).filter_by(name=name).first()
        if pose:
            session.delete(pose)
            console.print(f"[bold green]✓ Deleted Pose '{name}'.[/bold green]")
            deleted = True

    if not deleted:
        traj = session.query(Trajectory).filter_by(name=name).first()
        if traj:
            session.delete(traj)
            console.print(f"[bold green]✓ Deleted Trajectory '{name}'.[/bold green]")
            deleted = True

    if not deleted:
        c_run = session.query(ClusteringRun).filter_by(name=name).first()
        if c_run:
            session.delete(c_run)
            console.print(
                f"[bold green]✓ Deleted ClusteringRun '{name}' and associated clusters (CASCADE).[/bold green]"
            )
            deleted = True

    if not deleted:
        d_run = session.query(DockingRun).filter_by(name=name).first()
        if d_run:
            session.delete(d_run)
            console.print(
                f"[bold green]✓ Deleted DockingRun '{name}' (cached DockedPose records preserved).[/bold green]"
            )
            deleted = True

    if not deleted:
        lib_obj = session.query(Library).filter_by(name=name).first()
        if lib_obj:
            session.delete(lib_obj)
            console.print(
                f"[bold green]✓ Deleted Library tag '{name}' (substances and docking cache preserved).[/bold green]"
            )
            deleted = True

    if not deleted:
        st = session.query(SubstanceState).filter_by(state_hash=name).first()
        if st:
            pose_ids = [p.id for p in st.poses]
            affected_systems: dict[int, System] = {}
            candidate_frames: dict[int, ReceptorFrame] = {}
            for p in st.poses:
                candidate_frames[p.receptor_frame_id] = p.receptor_frame
                for s_lig in p.systems:
                    affected_systems[s_lig.id] = s_lig
                    candidate_frames[s_lig.receptor_frame_id] = s_lig.receptor_frame
                for s_cof in p.cofactor_systems:
                    affected_systems[s_cof.id] = s_cof
                    candidate_frames[s_cof.receptor_frame_id] = s_cof.receptor_frame

            sys_ids_to_del = set(affected_systems.keys())
            frames_to_del: list[ReceptorFrame] = []
            for f_obj in candidate_frames.values():
                remaining_sys = [
                    s for s in f_obj.systems if s.id not in sys_ids_to_del
                ]
                if not remaining_sys:
                    frames_to_del.append(f_obj)

            affected_epik_run_ids = {ers.epik_run_id for ers in st.epik_run_states}
            frame_ids_to_del = {f_obj.id for f_obj in frames_to_del}

            for s_obj in affected_systems.values():
                if s_obj.receptor_frame_id not in frame_ids_to_del:
                    session.delete(s_obj)
            session.flush()

            for f_obj in frames_to_del:
                session.delete(f_obj)
            session.flush()

            session.delete(st)
            session.flush()

            for er_id in sorted(affected_epik_run_ids):
                er_obj = session.query(EpikRun).filter(EpikRun.id == er_id).first()
                if er_obj is not None and len(er_obj.run_states) == 0:
                    session.delete(er_obj)

            console.print(
                f"[bold green]✓ Deleted SubstanceState '{name}' "
                f"(cascaded {len(pose_ids)} pose(s), {len(affected_systems)} system(s), "
                f"{len(frames_to_del)} orphaned frame(s)).[/bold green]"
            )
            deleted = True

    if not deleted:
        sub = (
            session.query(Substance)
            .filter((Substance.name == name) | (Substance.inchikey == name))
            .first()
        )
        if sub:
            session.delete(sub)
            console.print(
                f"[bold green]✓ Deleted Chemical Substance '{name}'.[/bold green]"
            )
            deleted = True

    if deleted:
        session.commit()
    else:
        console.print(f"[bold red]✗ Item '{name}' not found in database.[/bold red]")

    session.close()
