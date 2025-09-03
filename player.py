#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# Uncover game

# Compared to the standard game:
# 1. The list of words is constrained.
# 2. The order of players is random at each round.
# 3. The votes are secret.

# List of available words, taken from the Small World of Words

import numpy as np
from sknetwork.data import load_netset

data = load_netset("swow")
adjacency = data.adjacency  # graph (if needed)
words = [str(word) for word in data.names]  # words
vector = np.array(words)

# Functions to complete; your code must run fast (less than 100ms on a laptop)

# Functions to complete; your code must run fast (less than 100ms on a laptop)


def speak(
    n_players, player, secret_word="", list_words=[], list_players=[], roles=dict()
) -> str:
    """
    Give a word to other players.
    The word must belong to the list of available words.
    It cannot be the secret word, nor a word that has already been given.

    Parameters
    ----------
    n_players: int
        Number of players.
    player: int
        Your player id (from 1 to n_players).
    secret_word: string
        Your secret word (empty string if Mr White).
    list_words: list of string
        List of words given since the start of the game (empty if you start).
    list_players: list of int
        List of players having spoken since the start of the game (empty if you start).
    roles: dict
        Known roles.
        Key = player, Value = role ("C" for Civilian, "U" for Undercover, "W" for Mr White).

    Examples
    --------
    > speak(5, 4, "cat", ["milk"], [3])
    > "lion"

    > speak(5, 4, "cat", ["milk", "lion", "house", "cheese", "friend"], [3, 4, 2, 1, 5], {2: "U"})
    > "sleep"
    """

    if not secret_word and not list_words:
        return np.random.choice(words)

    last_word = secret_word if not list_words else list_words[-1]
    last_word_index = np.where(vector == last_word)[0][0]
    row = adjacency[last_word_index]

    candidate_indices = row.indices
    candidate_weights = row.data
    candidate_words = vector[candidate_indices]

    mask = ~np.isin(candidate_words, list_words)

    if not np.any(mask):
        remaining_words = np.setdiff1d(vector, list_words)
        return np.random.choice(remaining_words) if remaining_words.size > 0 else ""

    valid_weights = candidate_weights[mask]
    valid_words = candidate_words[mask]
    best_word = valid_words[np.argmax(valid_weights)]

    return best_word


def vote(
    n_players, player, secret_word="", list_words=[], list_players=[], roles=dict()
) -> int:
    """
    Vote for a player to eliminate at the end of a round.
    The returned player index cannot be yours, nor a player that has already been eliminated (role known).

    Parameters
    ----------
    n_players: int
        Number of players.
    player: int
        Your player id (from 1 to n_players).
    secret_word: string
        Your secret word (empty string if Mr White).
    list_words: list of string
        List of words given since the start of the game (empty if you start).
    list_players: list of int
        List of players having spoken since the start of the game (empty if you start).
    roles: dict
        Known roles.
        Key = player, Value = role ("C" for Civilian, "U" for Undercover, "W" for Mr White).

    Example
    -------
    > vote(5, 4, "cat", ["milk", "lion", "house", "cheese", "friend"], [3, 4, 2, 1, 5])
    > 2
    """

    eligible_players = np.array(
        [p for p in range(1, n_players + 1) if p != player and p not in roles]
    )

    if eligible_players.size == 0:
        return int(
            np.random.choice([p for p in range(1, n_players + 1) if p != player])
        )

    if not secret_word:
        return int(np.random.choice(eligible_players))

    secret_word_idx = np.where(vector == secret_word)[0][0]

    row = adjacency[secret_word_idx]
    candidate_indices = row.indices
    candidate_weights = row.data

    word_indices = np.array([np.where(vector == w)[0][0] for w in list_words])

    index_to_weight = dict(zip(candidate_indices, candidate_weights))
    weights_for_words = np.array([index_to_weight.get(idx, 0) for idx in word_indices])

    valid_mask = np.isin(list_players, eligible_players)
    if not np.any(valid_mask):
        return int(np.random.choice(eligible_players))

    valid_weights = weights_for_words[valid_mask]
    valid_players = np.array(list_players)[valid_mask]

    return int(valid_players[np.argmin(valid_weights)])


def guess(n_players, player, list_words=[], list_players=[], roles=dict()) -> str:
    """
    You are Mr White and you have just been eliminated.
    Guess the secret word of Civilians.

    Parameters
    ----------
    n_players: int
        Number of players.
    player: int
        Your player id (from 1 to n_players).
    list_words: list of string
        List of words given since the start of the game (empty if you start).
    list_players: list of int
        List of players having spoken since the start of the game (empty if you start).
    roles: dict
        Known roles (including yours as Mr White).
        Key = player, Value = role ("C" for Civilian, "U" for Undercover, "W" for Mr White).

    Example
    -------
    > guess(5, 1, ["milk", "lion", "house", "cheese", "friend"], [3, 4, 2, 1, 5])
    > "cat"
    """

    if not list_words:
        return np.random.choice(words)
    return list_words[-1]
