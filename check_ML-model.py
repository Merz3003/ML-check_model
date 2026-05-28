"""
Симуляция экономической эффективности автоматизированной оценки
кредитного риска с использованием машинного обучения при деградации данных
 
Авторы: Мерзликин Михаил, Чернышев Артём
ИТМО, 2026
 
Использование:
    python simulation_scoring_degradation.py
 
Для адаптации к реальным данным замените параметры в блоке
"ПАРАМЕТРЫ ПОРТФЕЛЯ" на значения вашего кредитного портфеля.
 
Требования:
    Python 3.8+
    numpy
"""
 
import numpy as np
 
np.random.seed(42)
 
# ─── ПАРАМЕТРЫ ПОРТФЕЛЯ ───────────────────────────────────────────────────────
# Замените эти значения на параметры вашего портфеля
 
N         = 10_000      # число кредитных заявок в месяц
EAD       = 500_000     # средняя сумма кредита, руб.
LGD       = 0.45        # коэффициент потерь при дефолте (Loss Given Default)
R_ANNUAL  = 0.18        # годовая процентная ставка
T         = 12          # горизонт моделирования, месяцев
PD_BASE   = 0.05        # базовая вероятность дефолта (Probability of Default)
 
RETRAIN_COST    = 2_000_000   # стоимость одного переобучения модели, руб.
MANUAL_OVERHEAD = 5_000_000   # доп. операционные расходы ручного режима, руб./мес.
 
# Порог отсечения скоринговой модели
CUTOFF = 0.10
 
# Скорости дрейфа для анализа
DRIFT_RATES = [0.00, 0.05, 0.10, 0.15, 0.20, 0.30]
 
# ─── СТРАТЕГИИ УПРАВЛЕНИЯ ─────────────────────────────────────────────────────
STRATEGIES = {
    "Без переобучения":           {"retrain_months": []},
    "Переобучение каждые 3 мес.": {"retrain_months": [3, 6, 9, 12]},
    "Переобучение каждые 6 мес.": {"retrain_months": [6, 12]},
    "Ручной режим":               {"retrain_months": None},
}
 
# ─── ФУНКЦИИ ──────────────────────────────────────────────────────────────────
 
def true_pd(t, drift_rate):
    """
    Истинная вероятность дефолта в момент t при заданной скорости дрейфа.
    Моделирует нарастающий дрейф концепта (Lu et al., 2019).
 
    PD_true(t) = PD_base * e^(λ * t/12)
    """
    return min(PD_BASE * np.exp(drift_rate * t / 12), 0.95)
 
 
def approval_rate(predicted_pd, cutoff=CUTOFF):
    """
    Доля одобренных кредитов как функция предсказанной PD.
    При predicted_pd << cutoff -> ~1.0 (одобряет почти всех).
    При predicted_pd >> cutoff -> ~0.0 (отклоняет почти всех).
    """
    x = (predicted_pd - cutoff) * 30
    return 1.0 / (1.0 + np.exp(x))
 
 
def month_economics(true_pd_val, predicted_pd_val, mode="auto"):
    """
    Экономика портфеля за один месяц.
 
    Параметры:
        true_pd_val      - истинная PD заёмщиков в данном месяце
        predicted_pd_val - PD, которую предсказывает модель
        mode             - "auto" (решение принимает модель)
                           "manual" (консервативный ручной андеррайтинг)
 
    Возвращает:
        net_profit  - чистая прибыль за месяц, руб.
        el          - ожидаемые потери (Expected Loss), руб.
        n_approved  - число одобренных кредитов
    """
    if mode == "manual":
        # Ручной режим: консервативный отбор
        # approval_rate снижается до 70%, но качество отбора лучше на 20%
        appr_rate   = 0.70
        actual_pd   = true_pd_val * 0.80
        n_approved  = int(N * appr_rate)
        n_defaults  = int(n_approved * actual_pd)
        n_performing = n_approved - n_defaults
        interest    = n_performing * EAD * (R_ANNUAL / 12)
        loss        = n_defaults * EAD * LGD
        net_profit  = interest - loss - MANUAL_OVERHEAD
        el          = n_defaults * EAD * LGD
 
    else:
        # Автоматический режим: решение принимает модель
        appr_rate   = approval_rate(predicted_pd_val)
        n_approved  = int(N * appr_rate)
        n_defaults  = int(n_approved * true_pd_val)
        n_performing = n_approved - n_defaults
        interest    = n_performing * EAD * (R_ANNUAL / 12)
        loss        = n_defaults * EAD * LGD
        net_profit  = interest - loss
        el          = n_defaults * EAD * LGD
 
    return net_profit, el, n_approved
 
 
# ─── ОСНОВНАЯ СИМУЛЯЦИЯ ───────────────────────────────────────────────────────
 
def run_simulation():
    """
    Запускает симуляцию для всех комбинаций drift_rate x стратегия.
    Возвращает словарь с агрегированными результатами.
    """
    results = {}
 
    for dr in DRIFT_RATES:
        results[dr] = {}
 
        for strategy_name, params in STRATEGIES.items():
            total_profit    = 0.0
            total_el        = 0.0
            total_retr_cost = 0.0
            last_retrain_t  = 0     # месяц последнего переобучения
            monthly         = []
 
            for t in range(1, T + 1):
                tpd  = true_pd(t, dr)
                mode = "auto"
 
                if params["retrain_months"] is None:
                    # Ручной режим: автоматика отключена
                    mode = "manual"
                    ppd  = tpd  # значение не используется в ручном режиме
                else:
                    if t in params["retrain_months"]:
                        # Переобучение: модель узнаёт актуальную PD
                        last_retrain_t   = t
                        total_retr_cost += RETRAIN_COST
                    # Модель предсказывает PD на уровне последнего переобучения
                    ppd = true_pd(last_retrain_t, dr)
 
                profit_t, el_t, appr_t = month_economics(tpd, ppd, mode)
                total_profit += profit_t
                total_el     += el_t
 
                monthly.append({
                    "t":           t,
                    "true_pd":     tpd,
                    "predicted_pd": ppd,
                    "net_profit":  profit_t / 1e6,
                    "el":          el_t / 1e6,
                    "n_approved":  appr_t,
                })
 
            results[dr][strategy_name] = {
                "net_profit":   (total_profit - total_retr_cost) / 1e6,
                "total_el":     total_el / 1e6,
                "retrain_cost": total_retr_cost / 1e6,
                "monthly":      monthly,
            }
 
    return results
 
 
# ─── ВЫВОД ТАБЛИЦ ─────────────────────────────────────────────────────────────
 
def print_table(title, rows, headers):
    print()
    print(title)
    col_w = max(len(h) for h in headers[1:]) + 4
    header_line = f"{headers[0]:>11} | " + " | ".join(f"{h:>{col_w}}" for h in headers[1:])
    print(header_line)
    print("-" * len(header_line))
    for row in rows:
        line = f"{row[0]:>11} | " + " | ".join(f"{v:>{col_w}}" for v in row[1:])
        print(line)
 
 
def main():
    results = run_simulation()
    strategy_names = list(STRATEGIES.keys())
 
    # ── Таблица 1: Чистая прибыль ────────────────────────────────────────────
    rows = []
    for dr in DRIFT_RATES:
        row = [f"{dr:.2f}"]
        row += [f"{results[dr][s]['net_profit']:.2f}" for s in strategy_names]
        rows.append(row)
 
    print_table(
        "ТАБЛИЦА 1. Совокупная чистая прибыль за 12 месяцев, млн руб.",
        rows,
        ["Drift λ"] + [s[:20] for s in strategy_names],
    )
 
    # ── Таблица 2: Ожидаемые потери ──────────────────────────────────────────
    rows = []
    for dr in DRIFT_RATES:
        row = [f"{dr:.2f}"]
        row += [f"{results[dr][s]['total_el']:.2f}" for s in strategy_names]
        rows.append(row)
 
    print_table(
        "ТАБЛИЦА 2. Совокупные ожидаемые потери (EL) за 12 месяцев, млн руб.",
        rows,
        ["Drift λ"] + [s[:20] for s in strategy_names],
    )
 
    # ── Таблица 3: Динамика PD и EL (сценарий "Без переобучения") ───────────
    print()
    print("ТАБЛИЦА 3. Динамика PD и EL, сценарий «Без переобучения»")
    print(f"{'Месяц':>6} | {'PD (λ=0.00)':>12} | {'EL, млн':>9} | {'PD (λ=0.30)':>12} | {'EL, млн':>9} | {'Прирост EL,%':>13}")
    print("-" * 75)
    s0  = results[0.00]["Без переобучения"]["monthly"]
    s30 = results[0.30]["Без переобучения"]["monthly"]
    for i in range(T):
        el0  = s0[i]["el"]
        el30 = s30[i]["el"]
        growth = ((el30 - el0) / el0 * 100)
        print(
            f"{i+1:>6} | {s0[i]['true_pd']:>12.4f} | {el0:>9.2f} | "
            f"{s30[i]['true_pd']:>12.4f} | {el30:>9.2f} | {growth:>12.1f}%"
        )
 
    # ── Таблица 4: Пороговый анализ ──────────────────────────────────────────
    print()
    print("ТАБЛИЦА 4. Пороговый анализ: окупается ли переобучение каждые 3 мес.")
    print(f"{'Drift λ':>9} | {'Без переобуч.':>15} | {'Перео. 3 мес.':>15} | {'Выгода':>10} | {'Затраты':>9} | {'Статус':>14}")
    print("-" * 85)
    for dr in DRIFT_RATES:
        no_r  = results[dr]["Без переобучения"]["net_profit"]
        re3   = results[dr]["Переобучение каждые 3 мес."]["net_profit"]
        cost  = results[dr]["Переобучение каждые 3 мес."]["retrain_cost"]
        delta = re3 - no_r
        status = "Окупается" if delta > 0 else "Не окупается"
        sign   = "+" if delta > 0 else ""
        print(
            f"{dr:>9.2f} | {no_r:>15.2f} | {re3:>15.2f} | "
            f"{sign}{delta:>9.2f} | {cost:>9.2f} | {status:>14}"
        )
 
    # ── Таблица 5: Сравнение с ручным режимом ────────────────────────────────
    print()
    print("ТАБЛИЦА 5. Автоматика без переобучения vs Ручной режим, млн руб.")
    print(f"{'Drift λ':>9} | {'Без переобуч.':>15} | {'Ручной режим':>14} | {'Разница':>10} | {'Эффективнее':>13}")
    print("-" * 72)
    for dr in DRIFT_RATES:
        auto   = results[dr]["Без переобучения"]["net_profit"]
        manual = results[dr]["Ручной режим"]["net_profit"]
        delta  = auto - manual
        winner = "Автомат" if delta > 0 else "Ручной режим"
        sign   = "+" if delta > 0 else ""
        print(
            f"{dr:>9.2f} | {auto:>15.2f} | {manual:>14.2f} | "
            f"{sign}{delta:>9.2f} | {winner:>13}"
        )
 
    print()
    print("=" * 60)
    print("Симуляция завершена.")
    print("Для адаптации к реальным данным измените параметры")
    print("в блоке ПАРАМЕТРЫ ПОРТФЕЛЯ в начале файла.")
    print("=" * 60)
 
 
if __name__ == "__main__":
    main()
