from collections import Counter
import numpy as np


def interaction_metrics(influence, lookup):
    # calculates sums

    attack = sum(e['relation'] == 'attack' for e in influence) # count attack edges (piece -> opposite-colour piece)
    defense = sum(e['relation'] == 'defend' for e in influence) # defence edges (piece -> same-colour piece)
    cross = sum((lookup[e['source']]['rank'] < 4) != (lookup[e['target']]['rank'] < 4) for e in influence) # count edges that cross the midline (4th/5th rank boundary)
    
    return {
        'attack_defense_balance': (attack-defense)/(attack+defense) if attack+defense else np.nan,
        'attack_edges': attack,
        'defense_edges': defense,
        'cross_midline_edges': cross,
        'cross_midline_ratio': cross/len(influence) if influence else np.nan,
    }


def player_interactions(influence, lookup):
    # wrapper function

    metrics = interaction_metrics(influence, lookup)
    targets = Counter(e['target'] for e in influence)

    return {
        'attack_edges': metrics['attack_edges'],
        'defense_edges': metrics['defense_edges'],
        'attack_defense_balance': metrics['attack_defense_balance'],
        'cross_midline_ratio': metrics['cross_midline_ratio'],
        'shared_influence_fraction': sum(v >= 2 for v in targets.values())/len(targets) if targets else 0., # proportion of squares w/ multiple source pieces
    }
