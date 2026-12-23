import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer


def specs_for(sd, jobs):
    XGB_KW = dict(
        max_depth=5,
        n_estimators=400,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_lambda=1.0,
        min_child_weight=5,
        tree_method="hist",
        max_bin=256,
        n_jobs=jobs,
    )
    specs = [
        (
            "XGBoost",
            False,
            False,
            lambda: xgb.XGBClassifier(objective="binary:logistic", random_state=sd, **XGB_KW),
            lambda: xgb.XGBRegressor(objective="reg:squarederror", random_state=sd, **XGB_KW),
        ),
        (
            "LightGBM",
            False,
            False,
            lambda: lgb.LGBMClassifier(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=sd,
                n_jobs=jobs,
                verbose=-1,
            ),
            lambda: lgb.LGBMRegressor(
                n_estimators=400,
                learning_rate=0.05,
                num_leaves=31,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=sd,
                n_jobs=jobs,
                verbose=-1,
            ),
        ),
        (
            "CatBoost",
            False,
            False,
            lambda: CatBoostClassifier(
                iterations=450,
                depth=6,
                learning_rate=0.06,
                random_seed=sd,
                thread_count=jobs,
                allow_writing_files=False,
                verbose=0,
            ),
            lambda: CatBoostRegressor(
                iterations=450,
                depth=6,
                learning_rate=0.06,
                random_seed=sd,
                thread_count=jobs,
                allow_writing_files=False,
                verbose=0,
            ),
        ),
        (
            "HistGBM",
            False,
            False,
            lambda: HistGradientBoostingClassifier(
                max_iter=300, max_depth=6, learning_rate=0.06, random_state=sd
            ),
            lambda: HistGradientBoostingRegressor(
                max_iter=300, max_depth=6, learning_rate=0.06, random_state=sd
            ),
        ),
        (
            "RandomForest",
            False,
            True,
            lambda: RandomForestClassifier(
                n_estimators=160,
                max_depth=16,
                min_samples_leaf=5,
                max_features="sqrt",
                random_state=sd,
                n_jobs=jobs,
            ),
            lambda: RandomForestRegressor(
                n_estimators=160,
                max_depth=16,
                min_samples_leaf=5,
                max_features="sqrt",
                random_state=sd,
                n_jobs=jobs,
            ),
        ),
        (
            "ExtraTrees",
            False,
            True,
            lambda: ExtraTreesClassifier(
                n_estimators=160,
                max_depth=18,
                min_samples_leaf=5,
                max_features="sqrt",
                random_state=sd,
                n_jobs=jobs,
            ),
            lambda: ExtraTreesRegressor(
                n_estimators=160,
                max_depth=18,
                min_samples_leaf=5,
                max_features="sqrt",
                random_state=sd,
                n_jobs=jobs,
            ),
        ),
        (
            "Logistic/Ridge",
            True,
            False,
            lambda: LogisticRegression(max_iter=400, C=1.0),
            lambda: Ridge(alpha=10.0),
        ),
        (
            "SplineGAM+Ridge",
            True,
            True,
            lambda: make_pipeline(
                SplineTransformer(n_knots=5, degree=3), LogisticRegression(max_iter=300, C=0.5)
            ),
            lambda: make_pipeline(SplineTransformer(n_knots=5, degree=3), Ridge(alpha=50.0)),
        ),
        (
            "Nystroem-RBF",
            True,
            True,
            lambda: make_pipeline(
                Nystroem(n_components=300, random_state=sd), LogisticRegression(max_iter=300, C=1.0)
            ),
            lambda: make_pipeline(Nystroem(n_components=300, random_state=sd), Ridge(alpha=10.0)),
        ),
        (
            "KNN-25",
            True,
            True,
            lambda: KNeighborsClassifier(
                n_neighbors=25, weights="distance", algorithm="brute", n_jobs=jobs
            ),
            lambda: KNeighborsRegressor(
                n_neighbors=25, weights="distance", algorithm="brute", n_jobs=jobs
            ),
        ),
    ]
    return specs
