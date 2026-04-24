Файлы нейросетевого классификатора неисправностей ППМ (версия v5)

Состав:
- ppm_fault_nn_cnn_v5_common.py   : общие функции загрузки Excel, очистки, выделения окон и архитектура 1D-CNN
- ppm_fault_nn_cnn_v5_train.py    : обучение модели по файлу вида "ideal + error blocks"
- ppm_fault_nn_cnn_v5_predict.py  : диагностика новой таблицы и вывод человеческого заключения
- ppm_fault_labels_template_v5.csv: таблица с именами ошибок, описанием и рекомендациями

Требуемые пакеты:
- numpy
- pandas
- openpyxl
- torch
- scikit-learn

Обучение:
python ppm_fault_nn_cnn_v5_train.py \
  --train-xlsx "Всерезультаты.xlsx" \
  --model-out "ppm_fault_cnn_v5_model.pt" \
  --label-map "ppm_fault_labels_template_v5.csv" \
  --report-out "train_report_nn_v5.json"

Диагностика новой таблицы:
python ppm_fault_nn_cnn_v5_predict.py \
  --input-xlsx "пример.xlsx" \
  --model-path "ppm_fault_cnn_v5_model.pt" \
  --pred-json-out "prediction_nn_v5.json" \
  --pred-csv-out "prediction_nn_v5.csv"

Важные замечания:
1. Для обучения ожидается Excel, где:
   - первые 16 столбцов = эталонный блок,
   - далее блоки по 16 столбцов для каждой ошибки.
2. Для диагностики можно подавать Excel с одним или несколькими блоками по 16 столбцов.
3.  Если Excel испортил часть чисел и превратил их в даты, код пытается автоматически восстановить такие значения.
