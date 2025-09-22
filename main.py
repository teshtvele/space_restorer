import pandas as pd
import numpy as np
import os
import joblib
import gc
from tqdm import tqdm
from sklearn.model_selection import train_test_split

from constants import (
    TRAIN_DATA_PATH, TASK_DATA_PATH, MODEL_FILE, THRESHOLD_FILE, SUBMISSION_FILE
)

from functions import (
    remove_spaces_and_targets, feats_for_boundary, build_model,
    predict_positions_with_pp, apply_domain_rules, make_submission
)

if __name__ == "__main__":
    print("--- Запуск скрипта восстановления пробелов (ML-подход) ---")

    model = None
    best_thr = 0.55

    if os.path.exists(MODEL_FILE) and os.path.exists(THRESHOLD_FILE):
        print(f"\nНайдены сохраненная модель ({MODEL_FILE}) и порог ({THRESHOLD_FILE}). Загрузка...")
        model = joblib.load(MODEL_FILE)
        with open(THRESHOLD_FILE, 'r') as f:
            best_thr = float(f.read())
        print(f"Модель и порог {best_thr:.2f} успешно загружены.")
    else:
        print("\nСохраненная модель или порог не найдены. Начинается обучение модели...")
        
        try:
            df_train_raw = pd.read_csv(TRAIN_DATA_PATH)
            print(f"Данные '{TRAIN_DATA_PATH}' успешно загружены.")
        except FileNotFoundError:
            raise FileNotFoundError(f"Ошибка: Файл '{TRAIN_DATA_PATH}' не найден. Убедитесь, что он находится в той же директории.")


        SAMPLE_SIZE = 50000
        if len(df_train_raw) > SAMPLE_SIZE:
            df_train_raw = df_train_raw.sample(n=SAMPLE_SIZE, random_state=42).reset_index(drop=True)
            print(f"Обучающий корпус ограничен до {SAMPLE_SIZE} строк.")


        train_corpus_raw = (df_train_raw['title'].fillna('') + " " + df_train_raw['description'].fillna('')).tolist()
        train_corpus_raw = [s.strip() for s in train_corpus_raw if s.strip()]
        
        print(f"Размер обучающего корпуса (сырые тексты): {len(train_corpus_raw)}")

        train_corpus_for_model, val_corpus_for_threshold = train_test_split(
            train_corpus_raw, test_size=0.1, random_state=42
        )
        print(f"Размер обучающей выборки для модели: {len(train_corpus_for_model)}")
        print(f"Размер валидационной выборки для оптимизации порога: {len(val_corpus_for_threshold)}")
        
        print("\nГенерация признаков для обучения модели...")
        X_train, y_train = [], []
        for s in tqdm(train_corpus_for_model, desc="Генерация признаков (обучение)"):
            ns, tgt = remove_spaces_and_targets(s)
            for i in range(len(ns)-1):
                X_train.append(feats_for_boundary(ns, i))
                y_train.append(tgt[i])
        print(f"Обучено на {len(y_train)} примерах границ.")

        print("Обучение модели Logistic Regression...")
        model = build_model().fit(X_train, y_train)
        print("Модель обучена.")
        
        del X_train, y_train, df_train_raw, train_corpus_raw, train_corpus_for_model
        gc.collect()
        print("Обучающие данные удалены из памяти.")


        print("\nГенерация признаков для валидационной выборки (оптимизация порога)...")
        val_feats_for_threshold = []
        true_positions_val_list = [] # Список наборов истинных позиций для каждого текста
        
        for s_raw in tqdm(val_corpus_for_threshold, desc="Генерация признаков (валидация)"):
            ns, tgt = remove_spaces_and_targets(s_raw)
            current_true_pos = {i+1 for i, val in enumerate(tgt) if val == 1}
            true_positions_val_list.append(current_true_pos)
            
            for i in range(len(ns)-1):
                val_feats_for_threshold.append(feats_for_boundary(ns, i))
        
        print(f"Сгенерировано {len(val_feats_for_threshold)} примеров для валидации порога.")


        print("\nПредсказание вероятностей на валидационной выборке...")
        if val_feats_for_threshold:
            val_probs = model.predict_proba(val_feats_for_threshold)[:, 1]
        else:
            val_probs = np.array([])
        print("Вероятности предсказаны.")


        print("\nОптимизация порога на валидационной выборке...")
        best_f1 = -1
        best_thr = 0.5
        thresholds = np.arange(0.3, 0.7, 0.01)

        for thr in tqdm(thresholds, desc="Поиск лучшего порога"):
            predicted_positions_val_for_thr = []
            
            temp_current_prob_idx = 0
            for s_raw in val_corpus_for_threshold:
                s0, _ = remove_spaces_and_targets(s_raw)
                num_boundaries = len(s0) - 1
                
                if num_boundaries <= 0:
                    predicted_positions_val_for_thr.append(set())
                    continue
                
                text_probs = val_probs[temp_current_prob_idx : temp_current_prob_idx + num_boundaries]
                
                pos_from_model = {i+1 for i, p in enumerate(text_probs) if p >= thr}
                final_pos = apply_domain_rules(s0, list(pos_from_model))
                predicted_positions_val_for_thr.append(set(final_pos))
                
                temp_current_prob_idx += num_boundaries

            f1_scores_for_thr = []
            for true_p, pred_p in zip(true_positions_val_list, predicted_positions_val_for_thr):
                if not true_p and not pred_p:
                    f1_scores_for_thr.append(1.0)
                    continue
                if not true_p or not pred_p:
                    f1_scores_for_thr.append(0.0)
                    continue
                
                precision = len(true_p.intersection(pred_p)) / len(pred_p)
                recall = len(true_p.intersection(pred_p)) / len(true_p)
                
                if (precision + recall) == 0:
                    f1_scores_for_thr.append(0.0)
                else:
                    f1_scores_for_thr.append(2 * (precision * recall) / (precision + recall))
                    
            mean_f1_for_thr = np.mean(f1_scores_for_thr)

            if mean_f1_for_thr > best_f1:
                best_f1 = mean_f1_for_thr
                best_thr = thr

        print(f"\nЛучший F1-score на валидации: {best_f1:.4f} при пороге: {best_thr:.2f}")


        print(f"Сохранение обученной модели в '{MODEL_FILE}' и порога в '{THRESHOLD_FILE}'...")
        joblib.dump(model, MODEL_FILE)
        with open(THRESHOLD_FILE, 'w') as f:
            f.write(str(best_thr))
        print("Модель и порог сохранены.")


        del val_feats_for_threshold, val_probs, true_positions_val_list, val_corpus_for_threshold
        gc.collect()
        print("Валидационные данные удалены из памяти.")


    print("\n--- Фаза инференса и генерации submission файла ---")


    print(f"Загрузка файла '{TASK_DATA_PATH}'...")
    task_ids = []
    task_texts_no_spaces = []
    try:
        with open(TASK_DATA_PATH, 'r', encoding='utf-8') as f:
            header = f.readline().strip()
            if header != "id,text_no_spaces":
                print(f"Предупреждение: Заголовок файла '{TASK_DATA_PATH}' не соответствует ожидаемому 'id,text_no_spaces'.")

            for line_num, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue
                
                first_comma_idx = line.find(',')
                if first_comma_idx == -1:
                    print(f"Предупреждение: Строка {line_num+2} не содержит запятых. Пропускается: '{line}'")
                    continue
                
                try:
                    item_id = int(line[:first_comma_idx])
                    text_content = line[first_comma_idx+1:]
                    task_ids.append(item_id)
                    task_texts_no_spaces.append(text_content)
                except ValueError:
                    print(f"Предупреждение: Не удалось распарсить ID в строке {line_num+2}. Пропускается: '{line}'")
                    continue
        
        if not task_ids:
            raise ValueError(f"Файл '{TASK_DATA_PATH}' пуст или не содержит корректных данных после заголовка.")

        df_task = pd.DataFrame({
            'id': task_ids,
            'text_no_spaces': task_texts_no_spaces
        })
        print(f"Файл '{TASK_DATA_PATH}' успешно загружен и распарсен.")
        
    except FileNotFoundError:
        raise FileNotFoundError(f"Ошибка: Файл '{TASK_DATA_PATH}' не найден. Убедитесь, что он находится в той же директории.")
    except Exception as e:
        raise Exception(f"Произошла ошибка при обработке файла '{TASK_DATA_PATH}': {e}")


    submission = make_submission(df_task, model, thr=best_thr).sort_values("id")
    submission.to_csv(SUBMISSION_FILE, index=False)


    print(f"\nФайл '{SUBMISSION_FILE}' успешно создан.")
    print("Пример submission файла:")
    print(submission.head())
    print("\n--- Скрипт завершен ---")