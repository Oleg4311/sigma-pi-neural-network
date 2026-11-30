# Sigma-Pi Neural Network

Учебный эксперимент: классификация изображений 3D-фигур свёрточной сетью с Sigma-Pi слоем (PyTorch) и отдельный маленький пример Sigma-Pi нейрона на NumPy.

Сделан в мае 2025 года (по датам коммитов). Автор — Олег Белый ([Oleg4311](https://github.com/Oleg4311)), full-stack разработчик.

## Содержимое

| Путь | Что это |
|------|---------|
| `train.py` | датасет, модель `SigmaPiSigmaNet`, обучение |
| `inference.py` | оценка на `TestDataset`, матрица ошибок |
| `sigma_pi_example.py` | Sigma-Pi нейрон и сеть на NumPy (только прямой проход, случайные веса) |
| `Dataset/`, `TestDataset/` | по 1000 PNG на класс: Cone, Cylinder, Parallelepiped, Pyramid, Sphere, Torus |
| `best_sigma_pi_sigma_model.pth` | сохранённые веса |

Архитектура: три свёрточных блока (64, 128, 192 канала) → global average pooling → Sigma-Pi слой (признаки делятся на 4 группы, выходы линейных преобразований перемножаются) → полносвязный слой → классификатор на 6 классов.

## Запуск

Репозиторий занимает около 200 МБ, в основном изображения.

```bash
python -m venv .venv
# активируйте окружение
pip install -r requirements.txt   # для GPU установите torch по инструкции с pytorch.org
python sigma_pi_example.py        # пример на NumPy
python train.py                   # обучение; перезапишет файл весов
python inference.py               # оценка; перезапишет confusion_matrix.png
```

## Результат

![Матрица ошибок](confusion_matrix.png)

На сохранённой в репозитории матрице ошибок верно распознано 5665 из 6000 изображений (94,4 %). Больше всего путаются Cylinder и Parallelepiped, Cone и Pyramid. Это результат автора из мая 2025 года; при доработке он **не воспроизводился**.

## Ограничения

- В исходном коде (тег `original`) аугментации обучающей выборки фактически отключались: валидационный `transform` заменял обучающий в общем объекте датасета. Сейчас это исправлено, поэтому новое обучение даст другие веса и метрики; сохранённые веса и матрица не пересчитывались.
- Версии зависимостей не зафиксированы.
- Файл весов — pickle: загружайте только файлы из доверенного источника (код использует `weights_only=True`).
- Происхождение изображений в репозитории не описано (в коде датасет называется Unity).
- Нет сравнения с базовой сетью без Sigma-Pi слоя, поэтому вклад слоя не оценён.

## Тесты

`pytest` проверяет пример на NumPy, Sigma-Pi слой, форму выхода и разбиение выборки на синтетических картинках. Без установленного torch тесты `test_train.py` пропускаются.

Доработки декабря 2026 года (README, тесты, CI, исправление разбиения) сделаны с помощью Claude Code.

## English

A May 2025 learning experiment: classifying six rendered 3D shapes with a small CNN that includes a Sigma-Pi layer (PyTorch), plus a NumPy forward-only Sigma-Pi example. The committed confusion matrix shows 5665/6000 correct (94.4%); it was not reproduced during the 2026 polish. A bug that disabled training augmentation has since been fixed, so retraining will give different results.
