"""Evaluate candidates against reference checkpoints and compute ELO."""

import os
import json

import jax.random as jrandom

from generals.core.env import GeneralsEnv

from evals.agent import Agent, _safe_load_config
from evals.matchup import play_match, compute_elo, merge_h2h


def discover_refs(folder):
    """Find reference checkpoints: each .eqx paired with same-name .yaml."""
    refs = []
    for fname in sorted(os.listdir(folder)):
        if not fname.endswith(".eqx"):
            continue
        name = fname.replace(".eqx", "")
        yaml_path = os.path.join(folder, name + ".yaml")
        if not os.path.exists(yaml_path):
            yaml_path = os.path.join(folder, "config.yaml")
        if not os.path.exists(yaml_path):
            print(f"WARNING: No config for {fname}, skipping")
            continue
        refs.append({"path": os.path.join(folder, fname), "yaml": yaml_path, "name": name})
    return refs


def load_refs(folder):
    """Load all reference agents from a folder."""
    agents = []
    for ref in discover_refs(folder):
        agent = Agent.load(ref["path"], ref["yaml"])
        agent.name = ref["name"]
        agents.append(agent)
    return agents


def ref_eval(candidates, ref_agents, ref_h2h, env, pool, num_games, truncation, key):
    """Play candidates vs refs, merge with precomputed ref-ref h2h, compute ELO.

    Each candidate plays every reference from both seats on the same sampled
    maps. ``num_games`` is games per seat. Returns (elo_ratings, h2h).
    """
    cand_names = [a.name for a in candidates]
    ref_names = [a.name for a in ref_agents]
    all_names = cand_names + ref_names

    h2h = {n: {} for n in all_names}
    for cand in candidates:
        for ref in ref_agents:
            key, mk = jrandom.split(key)
            p0_w, p0_l, p0_d = play_match(
                cand, ref, env, pool, num_games, truncation, mk)
            # Reuse mk so both seats see identical initial maps.
            ref_w, cand_w, p1_d = play_match(
                ref, cand, env, pool, num_games, truncation, mk)
            wins = p0_w + cand_w
            losses = p0_l + ref_w
            draws = p0_d + p1_d
            h2h[cand.name][ref.name] = {
                "wins": wins, "losses": losses, "draws": draws}
            h2h[ref.name][cand.name] = {
                "wins": losses, "losses": wins, "draws": draws}
            total = wins + losses + draws
            decisive = wins + losses
            dwr = wins / decisive * 100 if decisive > 0 else 0.0
            print(
                f"  {cand.name} vs {ref.name}: {wins}W/{losses}L/{draws}D "
                f"({dwr:.0f}% of decisive, {wins/total*100:.0f}% overall)"
            )

    full_h2h = merge_h2h(ref_h2h, h2h)
    ratings = compute_elo(all_names, full_h2h)
    return ratings, full_h2h
