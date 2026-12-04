"""
BASKETBOI

Copyright © 2026 Eric Gilbertson. All rights reserved.
See LICENSE.md for permitted use.
"""

import os
import json
import copy
import numpy as np
import pandas as pd
from functools import partial

from server.functions import fractional_year_since

np.set_printoptions(linewidth=np.inf)

with open(os.path.join("app", "data", "config.json"), "r") as file:
    config = json.load(file)


def recency_weight_function(x, z, b):
    """
    Historic weight function that takes a fractional year (x) and parameters z and b and calculates a downscaling factor
    """
    if x < z:
        val = 0
    elif x < z / 2:
        val = 2 * ((z - x) / z) ** 2
    elif x < 0:
        val = 1 - 2 * (x / z) ** 2
    else:
        val = 1
    return val**b


EVEN_WEIGHT_FUNCTION = lambda x: 1
HOME_WIN_WEIGHT_FUNCTION = partial(recency_weight_function, z=config["HOME_WIN_PR_PARAMETERS"]["z"], b=config["HOME_WIN_PR_PARAMETERS"]["b"])
TOTAL_SCORE_WEIGHT_FUNCTION = partial(recency_weight_function, z=config["TOTAL_SCORE_PARAMETERS"]["z"], b=config["TOTAL_SCORE_PARAMETERS"]["b"])


class Term:
    """
    Class that acts as a term inside a regression model
    """

    def __init__(self, constant_names, num_names, den_names):
        # class that holds how to calculate a model term from either the reference dataframe or a team object
        # uses a list of lists approach. Terms are added inside each list, multiplied across sublists. Can only nest 2 deep
        """
        Stores the names of columns for a constant term k, numerator n, denominator d, and degree a. Full term takes the form (kn/d)^a.
        """
        self.constant_names = constant_names
        self.num_names = num_names
        self.den_names = den_names
        self.degree = int(1)

    def value(self, ref_series: pd.Series):
        """
        Calculates the value of a term based on an input data series
        """
        constant = self._sub_value(self.constant_names, ref_series)
        num = self._sub_value(self.num_names, ref_series)
        den = self._sub_value(self.den_names, ref_series)
        return (constant * num / den) ** self.degree

    def _sub_value(self, item_list, ref_series=pd.DataFrame):
        """
        Handles the recursive relationship of these term lists.
        Terms inside the same list are added. Terms in different lists are multiplied together.
        For example, the term (1+2)*(3-4) gets read as [[1, 2], [3, -4]]
        This function dives deep and handles this recursion.
        """
        if item_list == []:
            return pd.Series([1] * len(ref_series))
        else:
            subval = None
            for item in item_list:
                if type(item) == list:
                    if not subval:
                        subval = 1
                    subval *= self._sub_value(item, ref_series)
                else:
                    if not subval:
                        subval = 0
                    subval += ref_series[item]
            return subval

    def set_degree(self, val):
        """
        Sets degree (exponent) of term
        """
        self.degree = int(val)


class Model:
    """
    Main model class that handles the behavior of combining many many terms and producing one prediction
    """

    def __init__(self, terms: list, target: str, bounds=[None, None], weight_func=EVEN_WEIGHT_FUNCTION):
        """
        Stores all needed values and initializes others for the Model class
        """
        self.terms = terms
        self.target = target
        self.bounds = bounds
        self.ref_date = None
        self.coeffs = None
        self.ref_Rsquared = None
        self.mask_type = None
        self.weight_func = weight_func

    def calculate_model(self, ref_data: pd.DataFrame):
        """
        Calculates all the coefficients required of the Model class based on reference data
        """
        # create values
        self.ref_date = np.max(ref_data["GAME_gameDate"])
        weights = np.array([self.weight_func(fractional_year_since(x["GAME_gameDate"], self.ref_date)) for _, x in ref_data.iterrows()])
        vandermonde = np.vstack([term.value(ref_data).to_numpy() for term in self.terms]).T
        yvals = ref_data[self.target].to_numpy().reshape(-1, 1)

        # straight up remove rows with any nan or inf
        mask = np.logical_and(~np.isnan(vandermonde).any(axis=1), ~np.isinf(vandermonde).any(axis=1))
        weights = weights[mask]
        vandermonde = vandermonde[mask]
        yvals = yvals[mask]

        # calculate, SVD on vandermonde
        Wmatrix = np.diag(weights)
        Amatrix = vandermonde.T @ Wmatrix @ vandermonde
        Bvector = vandermonde.T @ Wmatrix @ yvals
        self.coeffs = np.linalg.inv(Amatrix) @ Bvector
        SS_res = sum((yvals - vandermonde @ self.coeffs) ** 2)[0]
        SS_tot = sum((yvals - np.mean(yvals)) ** 2)[0]
        self.ref_Rsquared = 1 - SS_res / SS_tot

        # calculate and select filter mask type (linear or cubic?)
        xvals = self.value(ref_data)
        xvals = xvals[mask]
        m, b = np.polyfit(xvals, yvals, 1)
        k3, k2, k1, k0 = np.polyfit(xvals, yvals, 3)
        m, b = m[0], b[0]  # remove brackets
        k3, k2, k1, k0 = k3[0], k2[0], k1[0], k0[0]  # remove brackets
        liney = m * xvals + b
        cubey = k3 * xvals**3 + k2 * xvals**2 + k1 * xvals + k0
        liner2 = 1 - np.sum((yvals.T[0] - liney) ** 2) / np.sum((yvals.T[0] - np.mean(yvals)) ** 2)
        cuber2 = 1 - np.sum((yvals.T[0] - cubey) ** 2) / np.sum((yvals.T[0] - np.mean(yvals)) ** 2)
        if liner2 >= cuber2:
            self.m, self.b = m, b
            self.mask_type = "linear"
        else:
            self.k3, self.k2, self.k1, self.k0 = k3, k2, k1, k0
            self.mask_type = "cubic"

        # calculate model variance/std
        if self.mask_type == "linear":
            yhat_vals = xvals * self.m + self.b
        elif self.mask_type == "cubic":
            yhat_vals = self.k3 * xvals**3 + self.k2 * xvals**2 + self.k1 * xvals + self.k0
        else:
            raise ValueError(f"Cannot recognize model mask type: {self.mask_type}")
        resids = yvals.T[0] - yhat_vals
        mean = sum(weights * resids) / sum(weights)
        self.var = sum(weights * (resids - mean) ** 2) / sum(weights)
        self.std = np.sqrt(self.var)

    def value(self, input_data: pd.Series, apply_mask=False):
        """
        Calculates the vlaue of the model (prediction) for a given data series
        """
        vals = (np.nan_to_num(np.vstack([term.value(input_data).to_numpy() for term in self.terms]).T) @ self.coeffs).T[0]
        if apply_mask:
            if self.mask_type == "linear":
                vals = vals * self.m + self.b
            elif self.mask_type == "cubic":
                vals = self.k3 * vals**3 + self.k2 * vals**2 + self.k1 * vals + self.k0
            else:
                raise ValueError(f"Cannot recognize model mask type: {self.mask_type}")
        if self.bounds[0] or self.bounds[1]:
            vals = np.clip(vals, a_min=self.bounds[0], a_max=self.bounds[1])
        return vals


class DependentModel:
    """
    Model class that acts as a blend between two base models based on a probability
    """

    def __init__(self, win_model: Model, lose_model: Model):
        """
        Stores the two submodels required for a dependent model
        """
        self.win_model = win_model
        self.lose_model = lose_model
        self.home_win_pr_model = None

    def assign_home_pr_model(self, home_win_pr_model: Model):
        """
        Sets the home_win_pr_model parameter based on an initialized version of home win
        """
        if home_win_pr_model.coeffs is not None:
            self.home_win_pr_model = home_win_pr_model
        else:
            raise Exception("Cannot assign Win% model that hasn't been fully initialized")

    def calculate_model(self, ref_data: pd.DataFrame):
        """
        Calculates both the win and lose models for later valuation
        """
        win_data = ref_data[ref_data["GAME_homeWin"] == 1].reset_index()
        lose_data = ref_data[ref_data["GAME_homeWin"] == 0].reset_index()
        self.win_model.calculate_model(win_data)
        self.lose_model.calculate_model(lose_data)
        p_data = self.home_win_pr_model.value(ref_data)
        scalar_data = self._scalar_value(ref_data, p_data, apply_mask=True)
        # print(scalar_data)

    def _scalar_value(self, input_data: pd.Series, p=0.5, apply_mask=False):
        """
        Calculates the vlaue of the model (prediction) for a given data series and probability p
        """
        return p * self.win_model.value(input_data, apply_mask) + (1 - p) * self.lose_model.value(input_data, apply_mask)

    def value(self, input_data: pd.Series, line, p=0.5, apply_mask=False):
        """
        Full value output for dependnt model, on a scale of 0-1
        """
        print("--- warning, need to output a probability and change DependentModel.value()")
        return self._scalar_value(input_data, p, apply_mask)


# term bank, mostly for use inside this file
CONSTANT = Term([], [], [])

# home terms
HOME_WIN_PERCENTAGE = Term([], ["HOME_wins"], ["HOME_games_played"])
HOME_POINTS_FOR_PER_GAME = Term([], ["HOME_points_for"], ["HOME_games_played"])
HOME_POINTS_FOR_PER_GAME_2 = copy.deepcopy(HOME_POINTS_FOR_PER_GAME)
HOME_POINTS_FOR_PER_GAME_2.set_degree(2)
HOME_POINTS_FOR_PER_GAME_3 = copy.deepcopy(HOME_POINTS_FOR_PER_GAME)
HOME_POINTS_FOR_PER_GAME_3.set_degree(3)
HOME_POINTS_AGAINST_PER_GAME = Term([], ["HOME_points_against"], ["HOME_games_played"])
HOME_POINTS_AGAINST_PER_GAME_2 = copy.deepcopy(HOME_POINTS_AGAINST_PER_GAME)
HOME_POINTS_AGAINST_PER_GAME_2.set_degree(2)
HOME_POINTS_AGAINST_PER_GAME_3 = copy.deepcopy(HOME_POINTS_AGAINST_PER_GAME)
HOME_POINTS_AGAINST_PER_GAME_3.set_degree(3)
HOME_STREAK = Term([], ["HOME_streak"], [])
HOME_STREAK_2 = copy.deepcopy(HOME_STREAK)
HOME_STREAK_2.set_degree(2)
HOME_STREAK_3 = copy.deepcopy(HOME_STREAK)
HOME_STREAK_3.set_degree(3)
HOME_LAST10_W = Term([], ["HOME_last10_w"], [])
HOME_LAST10_L = Term([], ["HOME_last10_l"], [])
HOME_HOME_WIN_PERCENTAGE = Term([], ["HOME_home_wins"], ["HOME_home_games_played"])
HOME_HOME_WIN_PERCENTAGE_2 = copy.deepcopy(HOME_HOME_WIN_PERCENTAGE)
HOME_HOME_WIN_PERCENTAGE_2.set_degree(2)
HOME_HOME_WIN_PERCENTAGE_3 = copy.deepcopy(HOME_HOME_WIN_PERCENTAGE)
HOME_HOME_WIN_PERCENTAGE_3.set_degree(3)
HOME_HOME_POINTS_FOR_PER_GAME = Term([], ["HOME_home_points_for"], ["HOME_home_games_played"])
HOME_HOME_POINTS_FOR_PER_GAME_2 = copy.deepcopy(HOME_HOME_POINTS_FOR_PER_GAME)
HOME_HOME_POINTS_FOR_PER_GAME_2.set_degree(2)
HOME_HOME_POINTS_FOR_PER_GAME_3 = copy.deepcopy(HOME_HOME_POINTS_FOR_PER_GAME)
HOME_HOME_POINTS_FOR_PER_GAME_3.set_degree(3)
HOME_HOME_POINTS_AGAINST_PER_GAME = Term([], ["HOME_home_points_against"], ["HOME_home_games_played"])
HOME_HOME_POINTS_AGAINST_PER_GAME_2 = copy.deepcopy(HOME_HOME_POINTS_AGAINST_PER_GAME)
HOME_HOME_POINTS_AGAINST_PER_GAME_2.set_degree(2)
HOME_HOME_POINTS_AGAINST_PER_GAME_3 = copy.deepcopy(HOME_HOME_POINTS_AGAINST_PER_GAME)
HOME_HOME_POINTS_AGAINST_PER_GAME_3.set_degree(3)
HOME_HOME_STREAK = Term([], ["HOME_home_streak"], [])
HOME_HOME_STREAK_2 = copy.deepcopy(HOME_HOME_STREAK)
HOME_HOME_STREAK_2.set_degree(2)
HOME_HOME_STREAK_3 = copy.deepcopy(HOME_HOME_STREAK)
HOME_HOME_STREAK_3.set_degree(3)
HOME_HOME_LAST10_W = Term([], ["HOME_home_last10_w"], [])
HOME_HOME_LAST10_L = Term([], ["HOME_home_last10_l"], [])

# home terms dependent on who won the game
HOME_WIN_POINTS_FOR_PER_GAME = Term([], ["HOME_win_points_for"], ["HOME_wins"])
HOME_WIN_POINTS_AGAINST_PER_GAME = Term([], ["HOME_win_points_against"], ["HOME_wins"])
HOME_LOSS_POINTS_FOR_PER_GAME = Term([], ["HOME_loss_points_for"], ["HOME_losses"])
HOME_LOSS_POINTS_AGAINST_PER_GAME = Term([], ["HOME_loss_points_against"], ["HOME_losses"])
HOME_HOMEWIN_POINTS_FOR_PER_GAME = Term([], ["HOME_homewin_points_for"], ["HOME_home_wins"])
HOME_HOMEWIN_POINTS_AGAINST_PER_GAME = Term([], ["HOME_homewin_points_against"], ["HOME_home_wins"])
HOME_HOMELOSS_POINTS_FOR_PER_GAME = Term([], ["HOME_homeloss_points_for"], ["HOME_home_losses"])
HOME_HOMELOSS_POINTS_AGAINST_PER_GAME = Term([], ["HOME_homeloss_points_against"], ["HOME_home_losses"])

# away terms
AWAY_WIN_PERCENTAGE = Term([], ["AWAY_wins"], ["AWAY_games_played"])
AWAY_POINTS_FOR_PER_GAME = Term([], ["AWAY_points_for"], ["AWAY_games_played"])
AWAY_POINTS_FOR_PER_GAME_2 = copy.deepcopy(AWAY_POINTS_FOR_PER_GAME)
AWAY_POINTS_FOR_PER_GAME_2.set_degree(2)
AWAY_POINTS_FOR_PER_GAME_3 = copy.deepcopy(AWAY_POINTS_FOR_PER_GAME)
AWAY_POINTS_FOR_PER_GAME_3.set_degree(3)
AWAY_POINTS_AGAINST_PER_GAME = Term([], ["AWAY_points_against"], ["AWAY_games_played"])
AWAY_POINTS_AGAINST_PER_GAME_2 = copy.deepcopy(AWAY_POINTS_AGAINST_PER_GAME)
AWAY_POINTS_AGAINST_PER_GAME_2.set_degree(2)
AWAY_POINTS_AGAINST_PER_GAME_3 = copy.deepcopy(AWAY_POINTS_AGAINST_PER_GAME)
AWAY_POINTS_AGAINST_PER_GAME_3.set_degree(3)
AWAY_STREAK = Term([], ["AWAY_streak"], [])
AWAY_STREAK_2 = copy.deepcopy(AWAY_STREAK)
AWAY_STREAK_2.set_degree(2)
AWAY_STREAK_3 = copy.deepcopy(AWAY_STREAK)
AWAY_STREAK_3.set_degree(3)
AWAY_LAST10_W = Term([], ["AWAY_last10_w"], [])
AWAY_LAST10_L = Term([], ["AWAY_last10_l"], [])
AWAY_AWAY_WIN_PERCENTAGE = Term([], ["AWAY_away_wins"], ["AWAY_away_games_played"])
AWAY_AWAY_WIN_PERCENTAGE_2 = copy.deepcopy(AWAY_AWAY_WIN_PERCENTAGE)
AWAY_AWAY_WIN_PERCENTAGE_2.set_degree(2)
AWAY_AWAY_WIN_PERCENTAGE_3 = copy.deepcopy(AWAY_AWAY_WIN_PERCENTAGE)
AWAY_AWAY_WIN_PERCENTAGE_3.set_degree(3)
AWAY_AWAY_POINTS_FOR_PER_GAME = Term([], ["AWAY_away_points_for"], ["AWAY_away_games_played"])
AWAY_AWAY_POINTS_FOR_PER_GAME_2 = copy.deepcopy(AWAY_AWAY_POINTS_FOR_PER_GAME)
AWAY_AWAY_POINTS_FOR_PER_GAME_2.set_degree(2)
AWAY_AWAY_POINTS_FOR_PER_GAME_3 = copy.deepcopy(AWAY_AWAY_POINTS_FOR_PER_GAME)
AWAY_AWAY_POINTS_FOR_PER_GAME_3.set_degree(3)
AWAY_AWAY_POINTS_AGAINST_PER_GAME = Term([], ["AWAY_away_points_against"], ["AWAY_away_games_played"])
AWAY_AWAY_POINTS_AGAINST_PER_GAME_2 = copy.deepcopy(AWAY_AWAY_POINTS_AGAINST_PER_GAME)
AWAY_AWAY_POINTS_AGAINST_PER_GAME_2.set_degree(2)
AWAY_AWAY_POINTS_AGAINST_PER_GAME_3 = copy.deepcopy(AWAY_AWAY_POINTS_AGAINST_PER_GAME)
AWAY_AWAY_POINTS_AGAINST_PER_GAME_3.set_degree(3)
AWAY_AWAY_STREAK = Term([], ["AWAY_away_streak"], [])
AWAY_AWAY_STREAK_2 = copy.deepcopy(AWAY_AWAY_STREAK)
AWAY_AWAY_STREAK_2.set_degree(2)
AWAY_AWAY_STREAK_3 = copy.deepcopy(AWAY_AWAY_STREAK)
AWAY_AWAY_STREAK_3.set_degree(3)
AWAY_AWAY_LAST10_W = Term([], ["AWAY_away_last10_w"], [])
AWAY_AWAY_LAST10_L = Term([], ["AWAY_away_last10_l"], [])

# away terms dependent on who won
AWAY_WIN_POINTS_FOR_PER_GAME = Term([], ["AWAY_win_points_for"], ["AWAY_wins"])
AWAY_WIN_POINTS_AGAINST_PER_GAME = Term([], ["AWAY_win_points_against"], ["AWAY_wins"])
AWAY_LOSS_POINTS_FOR_PER_GAME = Term([], ["AWAY_loss_points_for"], ["AWAY_losses"])
AWAY_LOSS_POINTS_AGAINST_PER_GAME = Term([], ["AWAY_loss_points_against"], ["AWAY_losses"])
AWAY_AWAYWIN_POINTS_FOR_PER_GAME = Term([], ["AWAY_awaywin_points_for"], ["AWAY_away_wins"])
AWAY_AWAYWIN_POINTS_AGAINST_PER_GAME = Term([], ["AWAY_awaywin_points_against"], ["AWAY_away_wins"])
AWAY_AWAYLOSS_POINTS_FOR_PER_GAME = Term([], ["AWAY_awayloss_points_for"], ["AWAY_away_losses"])
AWAY_AWAYLOSS_POINTS_AGAINST_PER_GAME = Term([], ["AWAY_awayloss_points_against"], ["AWAY_away_losses"])

# model bank, these get exported to the other file(s) that want them
MODEL_HOME_WIN_PR = Model(
    [
        # constant
        CONSTANT,
        # home team params
        HOME_WIN_PERCENTAGE,
        HOME_POINTS_FOR_PER_GAME,
        HOME_POINTS_FOR_PER_GAME_2,
        HOME_POINTS_FOR_PER_GAME_3,
        HOME_POINTS_AGAINST_PER_GAME,
        HOME_POINTS_AGAINST_PER_GAME_2,
        HOME_POINTS_AGAINST_PER_GAME_3,
        HOME_STREAK,
        HOME_STREAK_2,
        HOME_STREAK_3,
        HOME_LAST10_W,
        HOME_LAST10_L,
        HOME_HOME_WIN_PERCENTAGE,
        HOME_HOME_WIN_PERCENTAGE_2,
        HOME_HOME_WIN_PERCENTAGE_3,
        HOME_HOME_POINTS_FOR_PER_GAME,
        HOME_HOME_POINTS_FOR_PER_GAME_2,
        HOME_HOME_POINTS_FOR_PER_GAME_3,
        HOME_HOME_POINTS_AGAINST_PER_GAME,
        HOME_HOME_POINTS_AGAINST_PER_GAME_2,
        HOME_HOME_POINTS_AGAINST_PER_GAME_3,
        HOME_HOME_STREAK,
        HOME_HOME_STREAK_2,
        HOME_HOME_STREAK_3,
        HOME_HOME_LAST10_W,
        HOME_HOME_LAST10_L,
        # HOME_WIN_POINTS_FOR_PER_GAME,
        # HOME_WIN_POINTS_AGAINST_PER_GAME,
        # HOME_LOSS_POINTS_FOR_PER_GAME,
        # HOME_LOSS_POINTS_AGAINST_PER_GAME,
        # HOME_HOMEWIN_POINTS_FOR_PER_GAME,
        # HOME_HOMEWIN_POINTS_AGAINST_PER_GAME,
        # HOME_HOMELOSS_POINTS_FOR_PER_GAME,
        # HOME_HOMELOSS_POINTS_AGAINST_PER_GAME,
        # away team params
        AWAY_WIN_PERCENTAGE,
        AWAY_POINTS_FOR_PER_GAME,
        AWAY_POINTS_FOR_PER_GAME_2,
        AWAY_POINTS_FOR_PER_GAME_3,
        AWAY_POINTS_AGAINST_PER_GAME,
        AWAY_POINTS_AGAINST_PER_GAME_2,
        AWAY_POINTS_AGAINST_PER_GAME_3,
        AWAY_STREAK,
        AWAY_STREAK_2,
        AWAY_STREAK_3,
        AWAY_LAST10_W,
        AWAY_LAST10_L,
        AWAY_AWAY_WIN_PERCENTAGE,
        AWAY_AWAY_WIN_PERCENTAGE_2,
        AWAY_AWAY_WIN_PERCENTAGE_3,
        AWAY_AWAY_POINTS_FOR_PER_GAME,
        AWAY_AWAY_POINTS_FOR_PER_GAME_2,
        AWAY_AWAY_POINTS_FOR_PER_GAME_3,
        AWAY_AWAY_POINTS_AGAINST_PER_GAME,
        AWAY_AWAY_POINTS_AGAINST_PER_GAME_2,
        AWAY_AWAY_POINTS_AGAINST_PER_GAME_3,
        AWAY_AWAY_STREAK,
        AWAY_AWAY_STREAK_2,
        AWAY_AWAY_STREAK_3,
        AWAY_AWAY_LAST10_W,
        AWAY_AWAY_LAST10_L,
        # AWAY_WIN_POINTS_FOR_PER_GAME,
        # AWAY_WIN_POINTS_AGAINST_PER_GAME,
        # AWAY_LOSS_POINTS_FOR_PER_GAME,
        # AWAY_LOSS_POINTS_AGAINST_PER_GAME,
        # AWAY_AWAYWIN_POINTS_FOR_PER_GAME,
        # AWAY_AWAYWIN_POINTS_AGAINST_PER_GAME,
        # AWAY_AWAYLOSS_POINTS_FOR_PER_GAME,
        # AWAY_AWAYLOSS_POINTS_AGAINST_PER_GAME,
    ],
    "GAME_homeWin",
    [0.05, 0.95],
    HOME_WIN_WEIGHT_FUNCTION,
)

MODEL_HOME_SPREAD = Model(
    [
        # constant
        CONSTANT,
        # home team params
        HOME_POINTS_FOR_PER_GAME,
        HOME_POINTS_AGAINST_PER_GAME,
        HOME_HOME_POINTS_FOR_PER_GAME,
        HOME_HOME_POINTS_AGAINST_PER_GAME,
        HOME_WIN_POINTS_FOR_PER_GAME,
        HOME_WIN_POINTS_AGAINST_PER_GAME,
        HOME_LOSS_POINTS_FOR_PER_GAME,
        HOME_LOSS_POINTS_AGAINST_PER_GAME,
        HOME_HOMEWIN_POINTS_FOR_PER_GAME,
        HOME_HOMEWIN_POINTS_AGAINST_PER_GAME,
        HOME_HOMELOSS_POINTS_FOR_PER_GAME,
        HOME_HOMELOSS_POINTS_AGAINST_PER_GAME,
        # away team params
        AWAY_POINTS_FOR_PER_GAME,
        AWAY_POINTS_AGAINST_PER_GAME,
        AWAY_AWAY_POINTS_FOR_PER_GAME,
        AWAY_AWAY_POINTS_AGAINST_PER_GAME,
        AWAY_WIN_POINTS_FOR_PER_GAME,
        AWAY_WIN_POINTS_AGAINST_PER_GAME,
        AWAY_LOSS_POINTS_FOR_PER_GAME,
        AWAY_LOSS_POINTS_AGAINST_PER_GAME,
        AWAY_AWAYWIN_POINTS_FOR_PER_GAME,
        AWAY_AWAYWIN_POINTS_AGAINST_PER_GAME,
        AWAY_AWAYLOSS_POINTS_FOR_PER_GAME,
        AWAY_AWAYLOSS_POINTS_AGAINST_PER_GAME,
    ],
    "GAME_spread",
)


TOTAL_SCORE_WIN_COMPONENT = Model(
    [
        # constant
        CONSTANT,
        # home team params
        HOME_POINTS_FOR_PER_GAME,
        HOME_POINTS_AGAINST_PER_GAME,
        HOME_HOME_POINTS_FOR_PER_GAME,
        HOME_HOME_POINTS_AGAINST_PER_GAME,
        HOME_WIN_POINTS_FOR_PER_GAME,
        HOME_WIN_POINTS_AGAINST_PER_GAME,
        # HOME_LOSS_POINTS_FOR_PER_GAME,
        # HOME_LOSS_POINTS_AGAINST_PER_GAME,
        HOME_HOMEWIN_POINTS_FOR_PER_GAME,
        HOME_HOMEWIN_POINTS_AGAINST_PER_GAME,
        # HOME_HOMELOSS_POINTS_FOR_PER_GAME,
        # HOME_HOMELOSS_POINTS_AGAINST_PER_GAME,
        # away team params
        AWAY_POINTS_FOR_PER_GAME,
        AWAY_POINTS_AGAINST_PER_GAME,
        AWAY_AWAY_POINTS_FOR_PER_GAME,
        AWAY_AWAY_POINTS_AGAINST_PER_GAME,
        # AWAY_WIN_POINTS_FOR_PER_GAME,
        # AWAY_WIN_POINTS_AGAINST_PER_GAME,
        AWAY_LOSS_POINTS_FOR_PER_GAME,
        AWAY_LOSS_POINTS_AGAINST_PER_GAME,
        # AWAY_AWAYWIN_POINTS_FOR_PER_GAME,
        # AWAY_AWAYWIN_POINTS_AGAINST_PER_GAME,
        AWAY_AWAYLOSS_POINTS_FOR_PER_GAME,
        AWAY_AWAYLOSS_POINTS_AGAINST_PER_GAME,
    ],
    "GAME_total",
    [0, None],
    TOTAL_SCORE_WEIGHT_FUNCTION,
)

TOTAL_SCORE_LOSE_COMPONENT = Model(
    [
        # constant
        CONSTANT,
        # home team params
        HOME_POINTS_FOR_PER_GAME,
        HOME_POINTS_AGAINST_PER_GAME,
        HOME_HOME_POINTS_FOR_PER_GAME,
        HOME_HOME_POINTS_AGAINST_PER_GAME,
        # HOME_WIN_POINTS_FOR_PER_GAME,
        # HOME_WIN_POINTS_AGAINST_PER_GAME,
        HOME_LOSS_POINTS_FOR_PER_GAME,
        HOME_LOSS_POINTS_AGAINST_PER_GAME,
        # HOME_HOMEWIN_POINTS_FOR_PER_GAME,
        # HOME_HOMEWIN_POINTS_AGAINST_PER_GAME,
        HOME_HOMELOSS_POINTS_FOR_PER_GAME,
        HOME_HOMELOSS_POINTS_AGAINST_PER_GAME,
        # away team params
        AWAY_POINTS_FOR_PER_GAME,
        AWAY_POINTS_AGAINST_PER_GAME,
        AWAY_AWAY_POINTS_FOR_PER_GAME,
        AWAY_AWAY_POINTS_AGAINST_PER_GAME,
        AWAY_WIN_POINTS_FOR_PER_GAME,
        AWAY_WIN_POINTS_AGAINST_PER_GAME,
        # AWAY_LOSS_POINTS_FOR_PER_GAME,
        # AWAY_LOSS_POINTS_AGAINST_PER_GAME,
        AWAY_AWAYWIN_POINTS_FOR_PER_GAME,
        AWAY_AWAYWIN_POINTS_AGAINST_PER_GAME,
        # AWAY_AWAYLOSS_POINTS_FOR_PER_GAME,
        # AWAY_AWAYLOSS_POINTS_AGAINST_PER_GAME,
    ],
    "GAME_total",
    [0, None],
    TOTAL_SCORE_WEIGHT_FUNCTION,
)

MODEL_TOTAL_SCORE = DependentModel(TOTAL_SCORE_WIN_COMPONENT, TOTAL_SCORE_LOSE_COMPONENT)
