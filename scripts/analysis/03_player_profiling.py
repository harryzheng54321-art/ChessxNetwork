import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from analysis_utils import (SUPPORTING, MIN_GAMES, load_players, analysis_dirs)


# ==========================================
# 1. GAME CLUSTER PROFILES
# ==========================================

def cluster_profiles(players, out):

    # Loading GMM probabilities
    probabilities = pd.read_csv(SUPPORTING / 'gmm' / 'gmm_cluster_probabilities.csv')

    # Merge w/ player dataset
    joined = players[['game_id', 'player']].merge(
        probabilities,
        on='game_id',
        validate='many_to_one', # so multiple player observations can correspond to single game, but each game only one set of GMM probabilities
        how='left',
        indicator=True
    )

    # Validation
    if not joined['_merge'].eq('both').all():
        raise ValueError('Missing GMM probabilities')

    joined = joined.drop(columns='_merge')

    # 3 plots for 3 GMMs
    fig, axes = plt.subplots(
        1, 3,
        sharey=True,
        figsize=(16, max(5, players.player.nunique() * .36))
    )

    for ax, name in zip(axes, ['game', 'network', 'combined']):

        columns = [
            c for c in probabilities
            if c.startswith(name + '__p')
        ] # because doesn't know number of components beforehand

        if not columns:
            raise ValueError(f'Missing GMM probabilities for {name}')

        if not np.allclose(joined[columns].sum(axis=1), 1):
            raise ValueError(f'Invalid GMM probabilities for {name}')

        # Player clustering profile
        profile = joined.groupby('player')[columns].mean().sort_index() # mean membership probability for each component

        # Visualisation
        profile = profile.rename(
            columns={c: f'C{c.split("__p")[1]}' for c in columns}
        )

        profile.plot.barh(
            stacked=True,
            ax=ax,
            legend=False
        )

        ax.set_xlim(0, 1)
        ax.set_xlabel('Mean membership probability')
        ax.set_title(name.capitalize())
        ax.legend(
            loc='upper center',
            bbox_to_anchor=(.5, -.15),
            ncol=4,
            fontsize=8
        )

    for ax in axes[1:]:
        ax.set_ylabel('')

    fig.suptitle(
        'Game-cluster profiles by player'
        ' (cluster labels specific to each representation)'
    )

    fig.tight_layout()
    fig.savefig(out / 'cluster_profiles.png',
                dpi=180, bbox_inches='tight')

    plt.close(fig)


# ==========================================
# 2. INDIVIDUAL FEATURE PROFILES
# ==========================================

def feature_profiles(players, keep, out, support):
    # 35 player-specific features

    features = [c for c in players if c.startswith(('game__', 'net__'))]

    # **Standardise separately for White and Black**
    z = players.groupby('colour')[features].transform(
        lambda x: (x - x.mean()) / x.std(ddof=0)
    )

    # Mean colour-adjusted z-score per player
    profile = (
        z.assign(player=players.player)
        .groupby('player')
        .mean()
        .loc[keep] # only eligible players (over 40 games)
    )

    profile.to_csv(support / 'player_feature_profiles.csv')

    # Visualisation
    # Common colour scale
    limit = max(float(np.nanmax(np.abs(profile.to_numpy()))), .01)

    for prefix in ['game__', 'net__']:

        sub = profile.filter(regex='^' + prefix)
        # separate for conventional and network features

        plt.figure(
            figsize=(
                max(9, len(sub.columns) * .35),
                max(4, len(sub) * .5)
            )
        )

        sns.heatmap(
            sub,
            cmap='vlag',
            center=0,
            vmin=-limit,
            vmax=limit,
            cbar_kws={'label': 'Mean colour-adjusted z-score'}
        )

        plt.title(
            'Conventional player features'
            if prefix == 'game__'
            else 'Network player features'
        )

        plt.tight_layout()
        plt.savefig(
            out / f'{prefix}player_profiles.png',
            dpi=180
        )

        plt.close()


# ==========================================
# 3. MAIN PROCESSING
# ==========================================

def main():

    out, support = analysis_dirs('players')

    players = load_players()

    # Only players with enough games observations
    counts = players.player.value_counts()
    keep = counts[counts >= MIN_GAMES].index

    selected = players[players.player.isin(keep)].copy()

    if selected.empty:
        raise ValueError('No players satisfy MIN_GAMES')

    counts.loc[keep].rename('n_games').to_csv(out / 'player_counts.csv')

    # Game cluster membership profiles
    cluster_profiles(selected, out)

    # Individual conventional and network feature profiles
    feature_profiles(players, keep, out, support)

    print(f'{len(players)} player-game observations')
    print(f'{len(keep)} eligible players')
    print(f'Main results: {out}')
    print(f'Supporting data: {support}')


if __name__ == '__main__':
    main()