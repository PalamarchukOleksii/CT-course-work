# Control Theory Course Work
# Комп'ютерна Теорія - Курсова Робота

Аналіз та синтез цифрових систем автоматичного керування.

## Структура проекту

```
CT-course-work/
├── src/                    # Основні модулі
│   ├── __init__.py        # Package exports
│   ├── config.py          # Параметри системи
│   ├── frequency.py       # Частотний аналіз
│   ├── stability.py       # Аналіз стійкості
│   ├── controller.py      # Регулятори (PI, LQR)
│   ├── simulation.py      # Симуляція системи
│   ├── optimization.py    # Оптимізація регуляторів
│   └── visualization.py   # Візуалізація
├── scripts/               # Окремі скрипти аналізу
│   ├── jury_analysis.py   # Аналіз за Джурі
│   ├── direct_synthesis.py # Прямий синтез
│   ├── resonance_method.py # Метод резонансу
│   └── lqr_design.py      # Проектування LQR
├── main_app.py            # Головний інтерактивний додаток
├── requirements.txt       # Залежності
└── README.md              # Документація
```

## Встановлення

```bash
# Клонування репозиторію
git clone <repository-url>
cd CT-course-work

# Створення віртуального середовища (опціонально)
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Встановлення залежностей
pip install -r requirements.txt
```

## Використання

### Інтерактивний режим

```bash
python main_app.py
```

### Окремі скрипти

```bash
# Аналіз стійкості за Джурі
python scripts/jury_analysis.py

# Метод прямого синтезу
python scripts/direct_synthesis.py

# Оптимізація методом резонансу
python scripts/resonance_method.py

# LQR регулятор
python scripts/lqr_design.py
```

### Використання як бібліотеки

```python
from src import (
    SystemParameters,
    JuryStabilityAnalyzer,
    PIController,
    ResonanceOptimizer,
    SystemSimulator
)

# Параметри системи
params = SystemParameters(
    k=8.29,      # Коефіцієнт підсилення
    T1=95,       # Стала часу 1
    T2=41,       # Стала часу 2
    T3=21,       # Стала часу 3
    tau=52,      # Час запізнення
    T0=33.8      # Період квантування
)

# Оптимізація регулятора
optimizer = ResonanceOptimizer(params)
results = optimizer.optimize()

print(f"Оптимальний період: T0 = {results.T0_opt:.2f}")
print(f"Kp = {results.Kp_opt:.6f}")
print(f"Ti = {results.TI_opt:.2f}")

# Створення регулятора
controller = PIController(
    Kp=results.Kp_opt,
    Ti=results.TI_opt,
    T0=results.T0_opt
)

# Симуляція
params.T0 = results.T0_opt
simulator = SystemSimulator(params)
t, y, u, e = simulator.simulate_step_response(controller, n_steps=500)
```

## Функціональність

### 1. Аналіз стійкості за критерієм Джурі
- Визначення граничного періоду квантування
- Побудова областей стійкості

### 2. Метод прямого синтезу
- Розрахунок параметрів ПІ-регулятора
- Варіації з різними значеннями λ

### 3. Метод резонансу
- Оптимізація періоду квантування
- Розрахунок оптимальних Kp та Ti

### 4. Аналіз стійкості
- Кореневий годограф
- Критерій Михайлова

### 5. LQR регулятор
- Лінійно-квадратичний оптимальний регулятор
- Симуляція з довільними початковими умовами

### 6. Візуалізація
- Діаграма Боде
- Діаграма Найквіста
- Графіки перехідних процесів

## Параметри системи за замовчуванням

| Параметр | Значення | Опис |
|----------|----------|------|
| k | 8.29 | Коефіцієнт підсилення |
| T1 | 95 | Перша стала часу |
| T2 | 41 | Друга стала часу |
| T3 | 21 | Третя стала часу |
| τ | 52 | Час запізнення |
| T0 | 33.8 | Період квантування |

## Формули

### Передавальна функція об'єкта
$$W_0(s) = \frac{k \cdot e^{-\tau s}}{(T_1 s + 1)(T_2 s + 1)(T_3 s + 1)}$$

### ПІ-регулятор
$$W_r(s) = K_p \left(1 + \frac{1}{T_i s}\right)$$

### Різницеве рівняння ПІ-регулятора
$$u_n = u_{n-1} + A_0 e_n + A_1 e_{n-1}$$

де:
- $A_0 = K_p (1 + T_0 / 2T_i)$
- $A_1 = -K_p (1 - T_0 / 2T_i)$

## Залежності

- numpy >= 1.20
- scipy >= 1.7
- matplotlib >= 3.4
- pandas >= 1.3

## Автор

Курсова робота з комп'ютерної теорії автоматичного керування.

## Ліцензія

MIT License
