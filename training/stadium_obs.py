"""Stadium geometry helpers shared by training and export."""

from __future__ import annotations


def stadium_obs_params(stadium: str) -> tuple[list[float], float, str | None]:
    from haxballgym import TransitionEngine
    from haxballgym.obs import DefaultObs
    from haxballgym.stadium import stadium_text

    is_classic = stadium in ("", "classic")
    eng = TransitionEngine(1, 1, 1, stadium=None if is_classic else stadium)
    ob = DefaultObs(pos_coef="auto")
    ob.reset(eng.snapshot())
    goal_x = float(max(abs(eng._goal_p0[:, 0]).max(), abs(eng._goal_p1[:, 0]).max()))
    hbs = None if is_classic else stadium_text(stadium)
    return [float(ob.pos_coef[0]), float(ob.pos_coef[1])], goal_x, hbs
