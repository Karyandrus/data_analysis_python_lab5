import pandas as pd
import matplotlib.pyplot as plt
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import f1_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import BaggingClassifier, RandomForestClassifier

RANDOM_STATE = 67

def load_data(path):
    df = pd.read_csv(path)
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    return X, y

def build_models():
    """Создаёт модели и пространства гиперпараметров."""
    models = {}

    # Задание 1: бэггинг деревьев решений.
    bagging = BaggingClassifier(
        estimator=DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    bagging_params = {
        "n_estimators": [10, 25, 50],
        "max_samples": [0.5, 0.75, 1.0],
        "max_features": [0.7, 1.0],
        "estimator__max_depth": [None, 5, 10, 15],
        "estimator__min_samples_leaf": [1, 2, 5],
    }
    models["Bagging"] = (bagging, bagging_params)

    # Задание 1: случайный лес.
    random_forest = RandomForestClassifier(
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_params = {
        "n_estimators": [150, 250, 400],
        "max_depth": [None, 8, 12, 18],
        "min_samples_split": [2, 5, 10],
        "min_samples_leaf": [1, 2, 4],
        "max_features": ["sqrt", 0.7],
        "class_weight": ["balanced", "balanced_subsample"],
    }
    models["RandomForest"] = (random_forest, rf_params)

    # Задание 1: LightGBM.
    lgbm = LGBMClassifier(
        objective="binary",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        verbosity=-1,
    )
    lgbm_params = {
        "n_estimators": [150, 250, 400],
        "learning_rate": [0.02, 0.05, 0.1],
        "num_leaves": [15, 31, 50],
        "max_depth": [-1, 6, 10],
        "min_child_samples": [10, 20, 40],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "class_weight": ["balanced"],
    }
    models["LightGBM"] = (lgbm, lgbm_params)

    # Задание 3: CatBoost.
    catboost = CatBoostClassifier(
        loss_function="Logloss",
        eval_metric="F1",
        verbose=False,
        random_seed=RANDOM_STATE,
        thread_count=-1,
        allow_writing_files=False,
    )
    cat_params = {
        "iterations": [300, 500, 700],
        "depth": [4, 6, 8],
        "learning_rate": [0.02, 0.05, 0.1],
        "l2_leaf_reg": [3, 5, 7, 9],
        "auto_class_weights": ["Balanced", "SqrtBalanced"],
    }
    models["CatBoost"] = (catboost, cat_params)

    return models

def main():
    X, y = load_data("creditcard.csv")

    print("Размер датасета:", X.shape)
    print("\nРаспределение классов:")
    print(y.value_counts().rename(index={0: "Легальные", 1: "Мошеннические"}))

    # Требуемое разбиение: 70% train, 30% test с сохранением пропорций классов.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE,)

    print(f"\nTrain: {X_train.shape}, Test: {X_test.shape}")
    print("Доля мошеннических операций в исходных данных:", round(y.mean(), 6))
    print("Доля мошеннических операций в тесте:", round(y_test.mean(), 6))

    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    results = []
    fitted_models = {}
    models = build_models()

    for name, (estimator, param_distributions) in models.items():
        print(f"\n{'=' * 65}\nПодбор гиперпараметров: {name}")

        search = RandomizedSearchCV(
            estimator=estimator,
            param_distributions=param_distributions,
            n_iter=8,                 # Увеличьте до 20-30 при наличии времени.
            scoring="f1_macro",
            cv=cv,
            refit=True,
            random_state=RANDOM_STATE,
            n_jobs=1,                 # Не запускать параллельно несколько тяжёлых моделей.
            verbose=1,
            error_score="raise",
        )

        search.fit(X_train, y_train)
        best_model = search.best_estimator_

        # Тестовая выборка не участвует в подборе параметров.
        y_pred = best_model.predict(X_test)
        test_macro_f1 = f1_score(y_test, y_pred, average="macro")

        results.append({
            "Модель": name,
            "CV macro F1": search.best_score_,
            "Test macro F1": test_macro_f1,
            "Параметры": search.best_params_,
        })
        fitted_models[name] = best_model

        print("Лучший CV macro F1:", round(search.best_score_, 6))
        print("Test macro F1:", round(test_macro_f1, 6))
        print("Лучшие параметры:", search.best_params_)

    results_df = pd.DataFrame(results).sort_values("Test macro F1", ascending=False)
    results_df.to_csv("model_results.csv", index=False, encoding="utf-8-sig")

    print("\n\nИТОГОВОЕ СРАВНЕНИЕ:")
    print(results_df[["Модель", "CV macro F1", "Test macro F1"]].to_string(index=False))

    # Матрица ошибок для модели с наибольшим тестовым macro F1.
    # Важно: тест используется только для итоговой оценки и выбора отчётной
    # модели согласно формулировке лабораторной.
    best_name = results_df.iloc[0]["Модель"]
    best_model = fitted_models[best_name]
    best_predictions = best_model.predict(X_test)

    print(f"\nЛучшая модель: {best_name}")
    print("\nОтчёт по классификации:")
    print(classification_report(
        y_test,
        best_predictions,
        target_names=["Легальная (0)", "Мошенническая (1)"],
        digits=4,
        zero_division=0,
    ))

    cm = confusion_matrix(y_test, best_predictions)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Легальная (0)", "Мошенническая (1)"],
    )
    disp.plot(cmap="Blues", values_format="d")
    plt.title(f"Матрица ошибок — {best_name}")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=160)
    plt.show()

    print("\nСохранены файлы: model_results.csv, confusion_matrix.png")

if __name__ == "__main__":
    main()