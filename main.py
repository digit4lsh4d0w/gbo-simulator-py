"""
Программа для симуляции гидролокатора бокового обзора (ГБО).

На вход подаётся карта высот морского дна (изображение в градациях серого).
На выходе — сонограмма: акустическое изображение, имитирующее работу
реального гидролокатора, установленного на подводном аппарате.

Маршрут аппарата проходит вдоль оси Y (сверху вниз по карте),
сканирование ведётся влево и вправо от центра (оси X).
"""

from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

DATA_PATH = Path("data")
RAW_PATH = DATA_PATH / "raw"
COMPUTED_PATH = DATA_PATH / "computed"


@dataclass
class SonarConfig:
    """Конфигурация симулятора ГБО.

    Attributes:
        auv_alt: Высота подводного аппарата над дном в метрах.
        num_beams: Количество лучей на один борт (всего лучей = num_beams * 2).
        terrain_following: Если True, аппарат огибает рельеф,
            сохраняя заданную высоту над дном.
        save_intermediates: Если True, сохраняет промежуточные
            изображения (градиент, освещённость, тени).
    """

    auv_alt: float = 50.0
    num_beams: int = 1024
    terrain_following: bool = True
    save_intermediates: bool = True


def load_and_normalize_heightmap(
    filepath: Path, max_elevation: float = 50.0
) -> np.ndarray:
    """Загружает карту высот из файла изображения и нормализует ее.

    Изображение переводится в формат float32, затем линейно
    масштабируется так, чтобы минимальное значение стало 0,
    а максимальное — max_elevation.

    Args:
        filepath: Путь к файлу изображения (PNG, JPEG и т.д.).
        max_elevation: Максимальная высота рельефа после нормализации.

    Returns:
        Двумерный массив numpy (height, width) с высотами рельефа.

    Raises:
        FileNotFoundError: Если файл не существует.
    """
    if not filepath.exists():
        raise FileNotFoundError(f"Файл {filepath} не найден.")

    elevation = np.array(Image.open(filepath)).astype(np.float32)

    elevation = elevation - np.min(elevation)
    if np.max(elevation) > 0:
        elevation = (elevation / np.max(elevation)) * max_elevation

    return elevation


def compute_shadows(dx: np.ndarray, dz: np.ndarray) -> np.ndarray:
    """Определяет акустические тени методом Line of Sight.

    Идея алгоритма: для каждого луча вычисляется угол визирования
    (тангенс угла = dz / dx). Затем последовательным проходом
    от аппарата к краю определяется, какие точки скрыты за
    предыдущими препятствиями.

    Если текущий угол меньше максимального угла среди всех
    предыдущих точек — точка находится в тени.

    Args:
        dx: Горизонтальные расстояния от аппарата до целей.
        dz: Вертикальные расстояния от аппарата до целей.

    Returns:
        Маска теней: True — тень, False — освещённая точка.
    """
    # Вычисляем тангенс угла визирования для каждой точки: tan(theta) = dz / dx.
    # Чем круче угол, тем выше точка относительно аппарата.
    # Если dx = 0 (луч строго вниз), заменяем на 1e-5, чтобы избежать деления на ноль.
    slopes = dz / np.maximum(np.abs(dx), 1e-5)

    # Двигаемся от аппарата к краю и на каждом шаге запоминаем
    # максимальный встреченный угол. Это — угол "линии горизонта":
    # если впереди был высокий пик, то после него всё, что ниже,
    # не видно и попадает в тень.
    horizon_slope = np.maximum.accumulate(slopes)

    # Точка в тени, если её угол визирования строго меньше текущего
    # горизонта. Вычитание 1e-4 защищает от ложных теней из-за
    # численного шума на ровном дне.
    return slopes < (horizon_slope - 1e-4)


def compute_lambert_intensity(
    dz_dx: np.ndarray,
    direction: int,
    dx: np.ndarray,
    dz: np.ndarray,
    dist: np.ndarray,
) -> np.ndarray:
    """Вычисляет интенсивность отражения по закону Ламберта.

    Закон Ламберта: интенсивность пропорциональна косинусу угла
    между падающим лучом и нормалью к поверхности.
    Математически это равно скалярному произведению единичного
    вектора луча и единичного вектора нормали.

    Вектор нормали к поверхности дна строится из градиента (dz/dx):
      n = (-dz/dx * direction, 1) / sqrt((dz/dx)^2 + 1)

    Единичный вектор направления луча (от цели к аппарату):
      ray = (-dx, -dz) / dist

    Args:
        dz_dx: Градиент высоты по оси X в точке цели.
        direction: Направление борта (+1 правый, -1 левый).
        dx: Горизонтальные расстояния от аппарата до целей.
        dz: Вертикальные расстояния от аппарата до целей.
        dist: Евклидовы расстояния от аппарата до целей.

    Returns:
        Массив значений освещённости в диапазоне [0, 1].
    """
    # Строим единичный вектор нормали к поверхности.
    # В двумерном сечении (X, Z) касательная к дну в точке имеет наклон dz/dx,
    # то есть её направляющий вектор — (1, dz_dx). Перпендикулярный ему вектор
    # нормали, направленный вверх: n = (-dz_dx * direction, 1).
    # Домножение на direction (= +/-1) корректирует знак так, чтобы нормаль
    # всегда была повёрнута в сторону аппарата для обоих бортов.
    # Длина этого вектора: sqrt(dz_dx^2 + 1). После нормировки получаем
    # единичную нормаль n̂.
    norm_len = np.sqrt(dz_dx**2 + 1.0)
    nx = -dz_dx * direction / norm_len
    nz = 1.0 / norm_len

    # Строим единичный вектор направления от цели к аппарату.
    # Разности координат: (x_center - x_target, auv_z - z_target) = (-dx, -dz).
    # Делим на длину луча dist, чтобы получить единичный вектор.
    ray_ux = -dx / dist
    ray_uz = -dz / dist

    # Интенсивность = скалярное произведение луча и нормали:
    # I = max(0, ray · n̂) = max(0, ray_ux * nx + ray_uz * nz).
    # Поскольку оба вектора единичные, скалярное произведение равно
    # косинусу угла между ними и лежит в [-1, 1].
    # Отрицательные значения (луч падает с обратной стороны склона)
    # обнуляются: энергия не может быть отрицательной.
    illumination = (ray_ux * nx) + (ray_uz * nz)
    return np.clip(illumination, 0, 1)


def simulate_sidescan_sonar(heightmap: np.ndarray, config: SonarConfig) -> dict:
    """Основной алгоритм симуляции ГБО.

    Последовательно обрабатывает каждую строку карты высот (трек
    аппарата вдоль оси Y). Для каждой строки:
      1. Вычисляет положения целей (лучи левого и правого борта).
      2. Определяет тени методом Line of Sight.
      3. Вычисляет освещённость по закону Ламберта.
      4. Комбинирует тени и освещённость в итоговую интенсивность.

    Результат: сонограмма шириной num_beams * 2 пикселей,
    где левая половина — левый борт, правая — правый борт.

    Args:
        heightmap: Двумерный массив высот (height, width).
        config: Параметры симуляции.

    Returns:
        Словарь с массивами:
          - sonar: итоговая сонограмма (H x num_beams*2)
          - illumination: карта освещённости без теней
          - shadow_mask: маска акустических теней
          - gradient: градиент высоты по оси X
    """
    height, width = heightmap.shape

    x_center = width // 2
    num_beams = config.num_beams
    track_y = np.arange(0, height)

    sonar_image = np.zeros((len(track_y), num_beams * 2))
    illumination_map = np.zeros((len(track_y), num_beams * 2))
    shadow_mask = np.zeros((len(track_y), num_beams * 2))

    # Предвычисляем градиент (уклон) дна по оси X для всей карты.
    # Градиент — это первая производная высоты по поперечной координате.
    # numpy.gradient использует центральные разности для внутренних точек:
    #   ∂Z/∂x ≈ (Z[y, x+1] - Z[y, x-1]) / 2
    # и односторонние разности на краях карты.
    # Положительное значение означает подъём дна вправо, отрицательное — влево.
    gradient_map = np.gradient(heightmap, axis=1)

    # Высота аппарата над уровнем отсчёта (не над дном) для режима
    # без огибания рельефа. Рассчитывается один раз по первой строке.
    first_row = heightmap[track_y[0]]
    fixed_auv_z = first_row[x_center] + config.auv_alt

    # Предвычисляем координаты целей для всех лучей.
    # offsets — массив расстояний от центра до каждого пикселя-цели,
    # от 0 до x_center, равномерно распределённых по num_beams точкам.
    offsets = np.linspace(0, x_center, num_beams)
    x_right = x_center + offsets
    x_left = x_center - offsets
    # Клиппинг защищает от выхода за границы карты: x_left может стать
    # отрицательным, x_right — превысить width - 1.
    x_left_idx = np.clip(x_left, 0, width - 1).astype(int)
    x_right_idx = np.clip(x_right, 0, width - 1).astype(int)

    # Режим огибания рельефа (terrain following).
    # Если активирован, высота аппарата auv_z пересчитывается на каждом
    # шаге как высота дна под ним плюс целевая высота полёта:
    #   auv_z[i] = heightmap[i, x_center] + auv_alt
    # Это имитирует работу альтиметра на реальном АНПА.
    # Если выключен — аппарат сохраняет постоянную глубину, рассчитанную
    # по первой строке карты.
    if config.terrain_following:
        auv_z_arr = heightmap[:, x_center] + config.auv_alt
    else:
        auv_z_arr = np.full(height, fixed_auv_z)

    for i, y_idx in enumerate(track_y):
        seabed_row = heightmap[y_idx]
        gradient_row = gradient_map[y_idx]
        auv_z = auv_z_arr[i]

        # Обрабатываем левый (direction = -1) и правый (direction = +1)
        # борта. Для каждого борта используется свой набор целей и
        # своя корректировка знака в законе Ламберта.
        for direction, x_tgt, x_tgt_idx in [
            (-1, x_left, x_left_idx),
            (1, x_right, x_right_idx),
        ]:
            z_targets = seabed_row[x_tgt_idx]

            # Геометрия луча: аппарат в точке (x_center, auv_z),
            # цель — в точке (x_target, z_target).
            # dx — горизонтальное расстояние (пиксели),
            # dz — вертикальное расстояние (метры, отрицательное, так как дно ниже),
            # dist — евклидово расстояние от аппарата до цели.
            dx = x_tgt - x_center
            dz = z_targets - auv_z
            dist = np.sqrt(dx**2 + dz**2)

            # Определяем акустические тени методом Line of Sight.
            # Алгоритм использует тот факт, что точка находится в тени,
            # если её угол визирования (dz/dx) меньше максимального угла
            # среди всех предыдущих (более близких к аппарату) точек.
            # Подробнее — в docstring функции compute_shadows.
            is_shadow = compute_shadows(dx, dz)

            # Вычисляем освещённость каждой точки по закону Ламберта.
            # Для цели берём градиент (dz/dx) в конкретной точке дна.
            # direction нужен для корректировки знака нормали в зависимости
            # от борта. Подробнее — в docstring compute_lambert_intensity.
            slope_at_target = gradient_row[x_tgt_idx]
            illumination = compute_lambert_intensity(
                slope_at_target, direction, dx, dz, dist
            )

            # Комбинируем тени и освещённость в итоговую интенсивность.
            # Освещённые точки: illumination * 0.8 + 0.2, где 0.2 — фоновая
            # подсветка (моделирует рассеянный звук и шумы гидрофона),
            # а 0.8 — gain-коэффициент.
            # Тени: нулевая интенсивность (абсолютно чёрные).
            intensity = np.where(~is_shadow, illumination * 0.8 + 0.2, 0.0)

            # Размещаем результаты на сонограмме.
            # Сонограмма шириной num_beams * 2: левая половина — левый борт,
            # правая — правый борт. Для левого борта массив инвертируется,
            # чтобы ближние к аппарату лучи были в центре изображения,
            # а дальние — на краях.
            if direction == -1:
                sonar_image[i, :num_beams] = intensity[::-1]
                illumination_map[i, :num_beams] = illumination[::-1]
                shadow_mask[i, :num_beams] = is_shadow[::-1]
            else:
                sonar_image[i, num_beams:] = intensity
                illumination_map[i, num_beams:] = illumination
                shadow_mask[i, num_beams:] = is_shadow

    # Нормализуем итоговую сонограмму к диапазону [0, 1].
    # Добавление 1e-5 предотвращает деление на ноль для пустых карт.
    sonar_image = sonar_image / (np.max(sonar_image) + 1e-5)

    return {
        "sonar": sonar_image,
        "illumination": illumination_map,
        "shadow_mask": shadow_mask,
        "gradient": gradient_map,
    }


def plot_and_save(
    image: np.ndarray,
    filename: Path,
    title: str,
    cmap: str = "gray",
    xlabel: str = "Поперечная координата, пиксели",
    ylabel: str = "Продольная координата, пиксели",
    clabel: str = "Значение",
    vmin=None,
    vmax=None,
):
    """Визуализирует и сохраняет изображение в высоком разрешении.

    Изображение переворачивается по вертикали (np.flipud) для
    математически корректной ориентации осей: 0 снизу, H сверху.

    Args:
        image: Двумерный массив для визуализации.
        filename: Путь для сохранения файла.
        title: Заголовок изображения.
        cmap: Цветовая карта matplotlib.
        xlabel: Подпись оси X.
        ylabel: Подпись оси Y.
        clabel: Подпись цветовой шкалы (colorbar).
        vmin: Минимальное значение шкалы (опционально).
        vmax: Максимальное значение шкалы (опционально).
    """
    plt.figure(figsize=(12, 8))

    plt.imshow(
        np.flipud(image),
        cmap=cmap,
        aspect="auto",
        vmin=vmin,
        vmax=vmax,
        origin="lower",
    )

    plt.title(title, fontsize=24, pad=20)
    plt.xlabel(xlabel, fontsize=18, labelpad=15)
    plt.ylabel(ylabel, fontsize=18, labelpad=15)
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)

    cbar = plt.colorbar()
    cbar.set_label(clabel, size=18, labelpad=15)
    cbar.ax.tick_params(labelsize=14)

    plt.tight_layout()
    plt.savefig(filename, dpi=300)
    print(f"Сохранено: {filename}")
    plt.close()


def main():
    """Точка входа: запускает полный цикл симуляции ГБО.

    1. Загружает карту высот.
    2. Запускает симуляцию.
    3. Сохраняет промежуточные результаты (если включено).
    4. Сохраняет итоговую сонограмму.
    """
    config = SonarConfig(
        auv_alt=50.0,
        num_beams=2048,
        terrain_following=True,
        save_intermediates=True,
    )

    heightmap_path = RAW_PATH / "ocean-surface-2.png"

    print(f"Загрузка карты высот: {heightmap_path}...")
    try:
        heightmap = load_and_normalize_heightmap(heightmap_path, max_elevation=50.0)
    except FileNotFoundError as e:
        print(f"Ошибка: {e}")
        return

    print("Запуск симуляции ГБО...")
    results = simulate_sidescan_sonar(heightmap, config)

    COMPUTED_PATH.mkdir(parents=True, exist_ok=True)

    if config.save_intermediates:
        print("Сохранение промежуточных результатов для презентации...")

        plot_and_save(
            heightmap,
            COMPUTED_PATH / "heightmap.webp",
            "Исходная карта высот",
            cmap="gray",
            clabel="Высота, м",
        )

        gradient_map = results["gradient"]

        # Вычисляем 2-й и 98-й перцентили градиента, чтобы отсечь
        # экстремальные выбросы и сделать шкалу читаемой.
        gradient_min = np.percentile(gradient_map, 2)
        gradient_max = np.percentile(gradient_map, 98)

        plot_and_save(
            gradient_map,
            COMPUTED_PATH / "gradient.webp",
            "Градиент (Уклон дна по оси X)",
            cmap="coolwarm",
            vmin=gradient_min,
            vmax=gradient_max,
            clabel="Уклон дна, ∂Z/∂x (м/пиксель)",
        )

        plot_and_save(
            results["illumination"],
            COMPUTED_PATH / "illumination.webp",
            "Освещенность (Закон Ламберта без теней)",
            cmap="gray",
            vmin=0,
            vmax=1,
            xlabel="Лучи эхолота",
            ylabel="Продольная координата, пиксели",
            clabel="Интенсивность отражения",
        )

        plot_and_save(
            results["shadow_mask"],
            COMPUTED_PATH / "shadows.webp",
            "Акустические тени",
            cmap="gray",
            xlabel="Лучи эхолота",
            ylabel="Продольная координата, пиксели",
            clabel="Маска тени (0 — свет, 1 — тень)",
        )

    print("Сохранение итоговой сонограммы...")
    plot_and_save(
        results["sonar"],
        COMPUTED_PATH / "result.webp",
        "Итоговая сонограмма ГБО",
        cmap="gray",
        vmin=0,
        vmax=1,
        xlabel="Лучи эхолота",
        ylabel="Продольная координата, пиксели",
        clabel="Интенсивность эхо-сигнала",
    )


if __name__ == "__main__":
    main()
