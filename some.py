import numpy as np
import matplotlib.pyplot as plt
import math
import sys

if sys.stdout.encoding and sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')


def safe_float_input(prompt):
    while True:
        s = input(prompt).strip().replace(',', '.')
        if not s:
            print("  Ошибка: пустой ввод. Попробуйте снова.")
            continue
        try:
            val = float(s)
        except (ValueError, OverflowError):
            print(f"  Ошибка: '{s}' не является допустимым числом. Попробуйте снова.")
            continue
        if math.isinf(val):
            print("  Ошибка: число выходит за пределы допустимого диапазона float. Попробуйте снова.")
            continue
        if math.isnan(val):
            print("  Ошибка: введено NaN. Попробуйте снова.")
            continue
        if abs(val) > 1e308:
            print("  Ошибка: число слишком велико. Допустимый диапазон: ±1.7976931348623157e+308. Попробуйте снова.")
            continue
        return val

def safe_int_input(prompt, min_val=None, max_val=None):
    while True:
        s = input(prompt).strip()
        if not s:
            print("  Ошибка: пустой ввод. Попробуйте снова.")
            continue
        try:
            val = int(s)
        except ValueError:
            print(f"  Ошибка: '{s}' не является целым числом. Попробуйте снова.")
            continue
        if min_val is not None and val < min_val:
            print(f"  Ошибка: число должно быть не менее {min_val}. Попробуйте снова.")
            continue
        if max_val is not None and val > max_val:
            print(f"  Ошибка: число должно быть не более {max_val}. Попробуйте снова.")
            continue
        return val

def read_from_console():
    n = safe_int_input("Введите количество точек (от 8 до 12): ", 8, 12)
    x = []
    y = []
    for i in range(n):
        print(f"Точка {i + 1}:")
        xi = safe_float_input(f"  x[{i + 1}] = ")
        yi = safe_float_input(f"  y[{i + 1}] = ")
        x.append(xi)
        y.append(yi)
    return np.array(x), np.array(y)

def read_from_file():
    while True:
        filename = input("Введите имя файла: ").strip()
        if not filename:
            print("  Ошибка: пустое имя файла. Попробуйте снова.")
            continue
        try:
            with open(filename, 'r') as f:
                lines = f.readlines()
        except FileNotFoundError:
            print(f"  Ошибка: файл '{filename}' не найден. Попробуйте снова.")
            continue
        except PermissionError:
            print(f"  Ошибка: нет доступа к файлу '{filename}'. Попробуйте снова.")
            continue
        except Exception as e:
            print(f"  Ошибка при чтении файла: {e}. Попробуйте снова.")
            continue

        x = []
        y = []
        valid = True
        for i, line in enumerate(lines):
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            parts = line.replace(',', '.').split()
            if len(parts) != 2:
                print(f"  Ошибка в строке {i + 1}: ожидается два числа через пробел.")
                valid = False
                break
            try:
                xi = float(parts[0])
                yi = float(parts[1])
                if math.isinf(xi) or math.isinf(yi) or math.isnan(xi) or math.isnan(yi):
                    print(f"  Ошибка в строке {i + 1}: число выходит за допустимый диапазон.")
                    valid = False
                    break
                x.append(xi)
                y.append(yi)
            except (ValueError, OverflowError):
                print(f"  Ошибка в строке {i + 1}: невозможно преобразовать в число.")
                valid = False
                break

        if not valid:
            continue
        if len(x) < 8 or len(x) > 12:
            print(f"  Ошибка: количество точек ({len(x)}) должно быть от 8 до 12. Попробуйте другой файл.")
            continue
        return np.array(x), np.array(y)

def polynomial_approximation(x, y, degree):
    n = len(x)
    m = degree + 1
    A = np.zeros((m, m))
    b = np.zeros(m)
    for i in range(m):
        for j in range(m):
            A[i][j] = np.sum(x ** (i + j))
        b[i] = np.sum(y * x ** i)

    try:
        coeffs = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None

    phi = np.zeros(n)
    for k in range(m):
        phi += coeffs[k] * x ** k
    return coeffs, phi

def exponential_approximation(x, y):
    if np.any(y <= 0):
        return "требуется y > 0 для всех точек"
    ln_y = np.log(y)
    res = polynomial_approximation(x, ln_y, 1)
    if res is None:
        return "вырожденная система уравнений (возможно, все x одинаковые)"
    lin_coeffs, _ = res
    a = math.exp(lin_coeffs[0])
    b = lin_coeffs[1]
    phi = a * np.exp(b * x)
    return (a, b), phi

def logarithmic_approximation(x, y):
    if np.any(x <= 0):
        return "требуется x > 0 для всех точек"
    ln_x = np.log(x)
    if np.all(ln_x == ln_x[0]):
        return "все значения ln(x) одинаковые — вырожденная система"
    res = polynomial_approximation(ln_x, y, 1)
    if res is None:
        return "вырожденная система уравнений"
    lin_coeffs, _ = res
    b = lin_coeffs[0]
    a = lin_coeffs[1]
    phi = a * np.log(x) + b
    return (a, b), phi

def power_approximation(x, y):
    if np.any(x <= 0):
        return "требуется x > 0 для всех точек"
    if np.any(y <= 0):
        return "требуется y > 0 для всех точек"
    ln_x = np.log(x)
    ln_y = np.log(y)
    if np.all(ln_x == ln_x[0]):
        return "все значения ln(x) одинаковые — вырожденная система"
    res = polynomial_approximation(ln_x, ln_y, 1)
    if res is None:
        return "вырожденная система уравнений"
    lin_coeffs, _ = res
    a = math.exp(lin_coeffs[0])
    b = lin_coeffs[1]
    phi = a * np.power(x, b)
    return (a, b), phi

def std_deviation(y, phi, n):
    return math.sqrt(np.sum((phi - y) ** 2) / n)

def pearson_correlation(x, y):
    n = len(x)
    x_mean = np.mean(x)
    y_mean = np.mean(y)
    numerator = np.sum((x - x_mean) * (y - y_mean))
    denom = math.sqrt(np.sum((x - x_mean) ** 2) * np.sum((y - y_mean) ** 2))
    if denom == 0:
        return 0.0
    return numerator / denom

def r_squared(y, phi):
    y_mean = np.mean(y)
    ss_res = np.sum((y - phi) ** 2)
    ss_tot = np.sum((y - y_mean) ** 2)
    if ss_tot == 0:
        return 1.0
    return 1.0 - ss_res / ss_tot

def r_squared_message(r2):
    if r2 >= 0.95:
        return "высокая точность аппроксимации"
    elif r2 >= 0.75:
        return "удовлетворительная аппроксимация"
    elif r2 >= 0.5:
        return "слабая аппроксимация"
    else:
        return "недостаточная точность аппроксимации"

def pearson_message(r):
    ar = abs(r)
    if ar >= 0.9:
        return "связь весьма высокая"
    elif ar >= 0.7:
        return "связь высокая"
    elif ar >= 0.5:
        return "связь заметная"
    elif ar >= 0.3:
        return "связь умеренная"
    else:
        return "связь слабая"

def format_poly(coeffs):
    terms = []
    for k in range(len(coeffs) - 1, -1, -1):
        c = coeffs[k]
        if k == 0:
            terms.append(f"{c:+.4f}")
        elif k == 1:
            terms.append(f"{c:+.4f}*x")
        else:
            terms.append(f"{c:+.4f}*x^{k}")
    s = " ".join(terms)
    if s.startswith('+'):
        s = s[1:]
    return s.strip()

def format_function(name, coeffs):
    if name in ("Линейная", "Полиномиальная 2-й степени", "Полиномиальная 3-й степени"):
        return "phi(x) = " + format_poly(coeffs)
    elif name == "Экспоненциальная":
        a, b = coeffs
        return f"phi(x) = {a:.4f} * e^({b:.4f}*x)"
    elif name == "Логарифмическая":
        a, b = coeffs
        return f"phi(x) = {a:.4f} * ln(x) + {b:.4f}"
    elif name == "Степенная":
        a, b = coeffs
        return f"phi(x) = {a:.4f} * x^{b:.4f}"
    return ""

def eval_function(name, coeffs, x_vals):
    if name in ("Линейная", "Полиномиальная 2-й степени", "Полиномиальная 3-й степени"):
        result = np.zeros_like(x_vals, dtype=float)
        for k in range(len(coeffs)):
            result += coeffs[k] * x_vals ** k
        return result
    elif name == "Экспоненциальная":
        a, b = coeffs
        return a * np.exp(b * x_vals)
    elif name == "Логарифмическая":
        a, b = coeffs
        return a * np.log(x_vals) + b
    elif name == "Степенная":
        a, b = coeffs
        return a * np.power(x_vals, b)
    return np.zeros_like(x_vals)

def print_results(results, x, y, n, output_lines):
    best_idx = 0
    best_delta = results[0][3]

    for idx, (name, coeffs, phi, delta, r2, r_pearson) in enumerate(results):
        header = f"\n{'-' * 60}\n  {name}\n{'-' * 60}"
        print(header)
        output_lines.append(header)

        func_str = f"  {format_function(name, coeffs)}"
        print(func_str)
        output_lines.append(func_str)

        if name in ("Линейная", "Полиномиальная 2-й степени", "Полиномиальная 3-й степени"):
            c_str = "  Коэффициенты: " + ", ".join(f"a{i}={coeffs[i]:.6f}" for i in range(len(coeffs)))
        else:
            a, b = coeffs
            c_str = f"  Коэффициенты: a={a:.6f}, b={b:.6f}"
        print(c_str)
        output_lines.append(c_str)

        d_str = f"  Среднеквадратичное отклонение (delta): {delta:.6f}"
        print(d_str)
        output_lines.append(d_str)

        r2_str = f"  Коэффициент детерминации (R^2): {r2:.6f} — {r_squared_message(r2)}"
        print(r2_str)
        output_lines.append(r2_str)

        if r_pearson is not None:
            p_str = f"  Коэффициент корреляции Пирсона (r): {r_pearson:.6f} — {pearson_message(r_pearson)}"
            print(p_str)
            output_lines.append(p_str)

        eps = phi - y
        tbl_header = f"\n  {'i':>3} {'x_i':>12} {'y_i':>12} {'phi(x_i)':>12} {'eps_i':>12}"
        print(tbl_header)
        output_lines.append(tbl_header)
        for i in range(n):
            row = f"  {i+1:>3} {x[i]:>12.6f} {y[i]:>12.6f} {phi[i]:>12.6f} {eps[i]:>12.6f}"
            print(row)
            output_lines.append(row)

        if delta < best_delta:
            best_delta = delta
            best_idx = idx

    return best_idx

def plot_results(results, x, y):
    x_min, x_max = np.min(x), np.max(x)
    margin = (x_max - x_min) * 0.15
    x_left = x_min - margin
    x_right = x_max + margin

    x_plot = np.linspace(max(x_left, 1e-9), x_right, 500)
    x_plot_full = np.linspace(x_left, x_right, 500)

    plt.figure(figsize=(14, 9))
    plt.scatter(x, y, color='red', zorder=5, label='Исходные данные', s=60, edgecolors='black')

    colors = ['#1f77b4', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#17becf']
    for idx, (name, coeffs, phi, delta, r2, _) in enumerate(results):
        color = colors[idx % len(colors)]
        lbl = f'{name} (δ={delta:.4f}, R²={r2:.4f})'
        try:
            if name in ("Логарифмическая", "Степенная"):
                xp = x_plot[x_plot > 0]
                yp = eval_function(name, coeffs, xp)
                mask = np.isfinite(yp)
                plt.plot(xp[mask], yp[mask], color=color, label=lbl, linewidth=1.8)
            else:
                yp = eval_function(name, coeffs, x_plot_full)
                mask = np.isfinite(yp) & (np.abs(yp) < 1e6)
                plt.plot(x_plot_full[mask], yp[mask], color=color, label=lbl, linewidth=1.8)
        except Exception:
            pass

    plt.xlabel('x', fontsize=13)
    plt.ylabel('y', fontsize=13)
    plt.title('Аппроксимация функции методом наименьших квадратов', fontsize=14)
    plt.legend(fontsize=9, loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('approximation.png', dpi=150)
    print("\nГрафик сохранён в файл 'approximation.png'.")
    plt.show()

def main():
    print("=" * 60)
    print("  АППРОКСИМАЦИЯ ФУНКЦИИ МЕТОДОМ НАИМЕНЬШИХ КВАДРАТОВ")
    print("=" * 60)

    while True:
        choice = input("\nВыберите способ ввода данных:\n  1 — из консоли\n  2 — из файла\nВаш выбор: ").strip()
        if choice == '1':
            x, y = read_from_console()
            break
        elif choice == '2':
            x, y = read_from_file()
            break
        else:
            print("  Ошибка: введите 1 или 2.")

    n = len(x)
    print(f"\nЗагружено {n} точек:")
    print(f"  {'i':>3} {'x_i':>12} {'y_i':>12}")
    for i in range(n):
        print(f"  {i+1:>3} {x[i]:>12.6f} {y[i]:>12.6f}")

    if np.all(x == x[0]):
        print("\n  Предупреждение: все значения x одинаковые — аппроксимация невозможна.")
        print("  Для аппроксимации необходимы различные значения x.")
        return

    results = []


    res = polynomial_approximation(x, y, 1)
    if res:
        coeffs, phi = res
        delta = std_deviation(y, phi, n)
        r2 = r_squared(y, phi)
        r = pearson_correlation(x, y)
        results.append(("Линейная", coeffs, phi, delta, r2, r))
    else:
        print("\n  Линейная аппроксимация невозможна (вырожденная система уравнений).")

    res = polynomial_approximation(x, y, 2)
    if res:
        coeffs, phi = res
        delta = std_deviation(y, phi, n)
        r2 = r_squared(y, phi)
        results.append(("Полиномиальная 2-й степени", coeffs, phi, delta, r2, None))
    else:
        print("\n  Полиномиальная 2-й степени невозможна (вырожденная система уравнений).")

    res = polynomial_approximation(x, y, 3)
    if res:
        coeffs, phi = res
        delta = std_deviation(y, phi, n)
        r2 = r_squared(y, phi)
        results.append(("Полиномиальная 3-й степени", coeffs, phi, delta, r2, None))
    else:
        print("\n  Полиномиальная 3-й степени невозможна (вырожденная система уравнений).")

    def try_nonlinear(name, res):
        if isinstance(res, str):
            print(f"\n  {name} аппроксимация невозможна ({res}).")
            return
        if isinstance(res, tuple) and len(res) == 2:
            coeffs, phi = res
            delta = std_deviation(y, phi, n)
            r2 = r_squared(y, phi)
            results.append((name, coeffs, phi, delta, r2, None))

    try_nonlinear("Экспоненциальная", exponential_approximation(x, y))

    try_nonlinear("Логарифмическая", logarithmic_approximation(x, y))

    try_nonlinear("Степенная", power_approximation(x, y))

    if not results:
        print("\nНи одна аппроксимация не может быть выполнена для данного набора данных.")
        return

    print("\n" + "=" * 60)
    print("  РЕЗУЛЬТАТЫ АППРОКСИМАЦИИ")
    print("=" * 60)

    output_lines = []
    output_lines.append("РЕЗУЛЬТАТЫ АППРОКСИМАЦИИ")
    output_lines.append(f"Количество точек: {n}")
    output_lines.append(f"x: {', '.join(f'{v:.6f}' for v in x)}")
    output_lines.append(f"y: {', '.join(f'{v:.6f}' for v in y)}")

    best_idx = print_results(results, x, y, n, output_lines)

    best_name, best_coeffs, best_phi, best_delta, best_r2, _ = results[best_idx]
    sep = "\n" + "=" * 60
    best_str = f"\n  НАИЛУЧШАЯ АППРОКСИМИРУЮЩАЯ ФУНКЦИЯ: {best_name}"
    best_func = f"  {format_function(best_name, best_coeffs)}"
    best_metrics = f"  delta = {best_delta:.6f}, R^2 = {best_r2:.6f}"
    print(sep)
    print(best_str)
    print(best_func)
    print(best_metrics)
    print("=" * 60)

    output_lines.append(sep)
    output_lines.append(best_str)
    output_lines.append(best_func)
    output_lines.append(best_metrics)

    try:
        with open("output.txt", "w", encoding="utf-8") as f:
            f.write("\n".join(output_lines))
        print("\nРезультаты сохранены в файл 'output.txt'.")
    except Exception as e:
        print(f"\nНе удалось сохранить результаты в файл: {e}")

    plot_results(results, x, y)


if __name__ == '__main__':
    main()
