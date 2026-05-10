import torch
import numpy as np
from sympy.stats.sampling.sample_numpy import numpy


def demonstrate_all_tensor_methods():
    print("ПРОВЕРКИ ТЕНЗОРОВ")
    print("=" * 40)

    # Создаем тестовые данные для демонстрации
    float_tensor = torch.tensor([1.0, 2.0, 3.0])
    int_tensor = torch.tensor([1, 2, 3])
    complex_tensor = torch.complex(
        torch.tensor([1.0, 2.0], dtype=torch.float32),
        torch.tensor([3.0, 4.0], dtype=torch.float32)
    )
    numpy_array = np.array([1, 2, 3])
    python_list = [1, 2, 3]

    # 1. torch.is_tensor(obj) - проверка является ли объект тензором PyTorch
    # Назначение: проверка, является ли объект тензором PyTorch
    print("1. torch.is_tensor(obj)")
    print(f"   Тензор: {torch.is_tensor(float_tensor)}")  # True
    print(f"   Numpy массив: {torch.is_tensor(numpy_array)}")  # False
    print(f"   Python список: {torch.is_tensor(python_list)}")  # False

    # 2. torch.is_storage(obj) - проверка является ли объект областью хранения данных тензора
    # Storage — это непрерывный одномерный блок памяти, в котором фактически хранятся данные тензора. Тензор —
    # - это "вид" (view) на этот блок памяти с определенной формой и страйдами.
    print("\n2. torch.is_storage(obj)")
    print(f"   Storage тензора: {torch.is_storage(float_tensor.storage())}")  # True
    print(f"   Сам тензор: {torch.is_storage(float_tensor)}")  # False

    print("\n ЧТО ТАКОЕ STORAGE")

    # Создаем тензор
    tensor = torch.tensor([[1, 2, 3], [4, 5, 6]])
    print("Тензор 2x3:")
    print(tensor)
    print(f"   Форма: {tensor.shape}")
    print(f"   Storage: {list(tensor.storage())}")
    print(f"   Storage размер: {tensor.storage().size()}")
    print(f"   Емкость storage: {tensor.storage().size()}")
    print(f"   Тип storage: {type(tensor.storage())}")


    # 3. torch.is_complex(input) - проверка комплексного числа
    # Комплексное число = два вещественных числа
    # complex_number = real_part + imag_part * 1j

    # Поэтому минимальный размер:
    # complex32 = float16 + float16 = 16 + 16 = 32 бита (не все операции поддерживают)
    # complex64 = float32 + float32 = 32 + 32 = 64 бита (чаще всего используется)
    # complex128 = float64 + float64 = 64 + 64 = 128 бит (для повышенной точности)
    print("\n3. torch.is_complex(input)")
    print(f"   Комплексный тензор: {torch.is_complex(complex_tensor)}")  # True
    print(f"   Вещественный тензор: {torch.is_complex(float_tensor)}")  # False
    # Представьте complex8 = 4 + 4 бита на компонент!
    # complex8: 4 бита на реальную и 4 на мнимую часть
    # Это всего 16 возможных значений для каждой части!


    # float8 (если бы существовал) имел бы:
    # - 1 бит знака
    # - 3 бита экспоненты
    # - 4 бита мантиссы
    # Диапазон значений: очень ограниченный!
    # complex16 = float8 + float8 - слишком мало

    # 4. torch.is_conj(input) - проверка сопряженного тензора (комплексно-сопряженным)
    print("\n4.torch.is_conj(input)")
    # Создаем комплексное число: 3 + 4i
    real_part = torch.tensor([3.0])
    imag_part = torch.tensor([4.0])
    complex_num = torch.complex(real_part, imag_part)

    # Комплексно-сопряженное: 3 - 4i
    conj_num = complex_num.conj()

    print(f"Исходное:    {complex_num}")  # (3+4j)
    print(f"Сопряженное: {conj_num}")  # (3-4j)
    print(f"is_conj исходного: {torch.is_conj(complex_num)}")  # False
    print(f"is_conj сопряженного: {torch.is_conj(conj_num)}")  # True
    # ЗАЧЕМ НУЖНО СОПРЯЖЕНИЕ?
    # 1) УМНОЖЕНИЕ КОМПЛЕКСНЫХ ЧИСЕЛ
    z1 = torch.complex(torch.tensor(2.0), torch.tensor(3.0))  # 2+3i
    z2 = z1.conj()  # 2-3i

    product = z1 * z2  # (2+3i)*(2-3i) = 4 + 6i - 6i -9i² = 4 + 9 = 13
    print(f"({z1}) * ({z2}) = {product}")  # (13+0j) - получаем действительное число!

    # 2) МОДУЛЬ КОМПЛЕКСНОГО ЧИСЛА
    magnitude = torch.sqrt(z1 * z2)  # √(z * ~z) = |z|
    print(f"Модуль {z1} = {magnitude}")  # √13
    # Модуль вычисляется через умножение на сопряженное

    # 5. torch.is_floating_point(input) - проверка вещественного числа
    # является ли тензор вещественным (float16/32/64) и не забываем про bfloat16
    print("\n5. torch.is_floating_point(input)")
    print(f"   Float тензор: {torch.is_floating_point(float_tensor)}")  # True
    print(f"   Int тензор: {torch.is_floating_point(int_tensor)}")  # False

    # 6. torch.is_nonzero(input) - является ли единственный элемент тензора ненулевым
    # это специализированная функция для проверки скалярных тензоров (тензоров с одним элементом).
    print("\n6. torch.is_nonzero(input)")
    print(f"   Тензор [1]: {torch.is_nonzero(torch.tensor([1]))}")  # True
    print(f"   Тензор [0]: {torch.is_nonzero(torch.tensor([0]))}")  # False

    # 7. torch.set_default_dtype(d) - установка типа данных по умолчанию
    # Назначение: установка типа данных по умолчанию для новых тензоров
    print("\n7. torch.set_default_dtype(d)")
    original_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    new_tensor = torch.tensor([1.0, 2.0, 3.0])
    print(f"   Новый тензор с dtype: {new_tensor.dtype}")  # torch.float64
    torch.set_default_dtype(original_dtype)  # возвращаем обратно

    # 8. torch.get_default_dtype() - получение типа данных по умолчанию
    print("\n8. torch.get_default_dtype()")
    print(f"   Текущий dtype по умолчанию: {torch.get_default_dtype()}")  # torch.float32

    # 9. torch.get_default_device() - получение устройства по умолчанию / аналогично set_default_device()
    # Возвращает устройство по умолчанию (cpu/cuda) для новых тензоров

    # Когда вы пишете просто:
    # tensor = torch.tensor([1, 2, 3])
    # PyTorch автоматически создает его на устройстве по умолчанию
    # Но на каком? Вот для этого и нужен get_default_device()!
    # нужен для того, чтобы понимать, где автоматически будут создаваться новые тензоры, когда вы не указываете
    # устройство явно.
    print("\n9. torch.get_default_device()")
    print(f"   Устройство по умолчанию: {torch.get_default_device()}")

    # 10. torch.set_default_tensor_type(t) - установка типа тензора по умолчанию
    print("\n10. torch.set_default_tensor_type(t)")
    original_type = torch.tensor([1.0]).type()
    torch.set_default_tensor_type(torch.DoubleTensor)
    new_tensor = torch.tensor([1.0, 2.0, 3.0])
    print(f"   Новый тип тензора: {new_tensor.type()}")  # torch.DoubleTensor
    torch.set_default_tensor_type(original_type)  # возвращаем обратно

    # 11. torch.numel(input) - Возвращает общее количество элементов в тензоре
    print("\n11. torch.numel(input)")
    print(f"   Простой тензор [1,2,3]: {torch.numel(torch.tensor([1, 2, 3]))} элементов")

    # 12. torch.set_printoptions() - настройка формата отображения тензоров при печати
    print("\n12. torch.set_printoptions()")
    # 1. Для отладки вычислений
    torch.set_printoptions(precision=8, sci_mode=False)

    # 2. Для компактного логирования
    torch.set_printoptions(precision=2, threshold=10, edgeitems=2)

    # 3. Для научных статей
    torch.set_printoptions(precision=4, sci_mode=True)
    torch.set_printoptions()  # сбрасываем настройки

    # 13. torch.set_flush_denormal(mode) - обработка денормализованных чисел
    # НОРМАЛИЗОВАННЫЕ числа (нормальный диапазон): float32: от ~1.2e-38 до ~3.4e+38
    # ДЕНОРМАЛИЗОВАННЫЕ числа (очень-очень маленькие): float32: меньше ~1.2e-38

    # torch.set_flush_denormal(mode) может быть недоступно для каких-то версий или называться по-другому
    print("\n13. torch.set_flush_denormal(mode)")
    #original_mode = torch.get_flush_denormal()
    #print(f"   Текущий режим: {original_mode}")

    # set_flush_denormal(False) - денормалы сохраняются (точность)
    # set_flush_denormal(True) - денормалы обнуляются (производительность)


def demonstrate_creation_ops():
    print("\n" + "=" * 60)
    print("СОЗДАНИЕ ТЕНЗОРОВ (CREATION OPS)")
    print("=" * 60)

    # Создадим базовый тензор для демонстраций like-методов
    base_tensor = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)

    # 1. torch.tensor() - основной конструктор
    print("\n1. torch.tensor(data, dtype=None, device=None, requires_grad=False)")
    # data - исходные данные (список, NumPy массив)
    # dtype - тип данных (torch.float32, torch.int64 и т.д.)
    # device - где хранить ('cpu', 'cuda')
    # requires_grad - нужно ли отслеживать градиенты
    data_list = [1, 2, 3, 4]
    tensor1 = torch.tensor(data_list, dtype=torch.float32, requires_grad=True)
    print(f"   Из списка: {tensor1}")
    print(f"   dtype: {tensor1.dtype}, requires_grad: {tensor1.requires_grad}")

    # 2. torch.sparse_coo_tensor() - разреженный тензор COO формата
    # COO (Coordinate Format) — формат хранения разреженных матриц.
    # Эффективное хранение матриц с большим количеством нулей.
    # Хранит только ненулевые элементы в виде пар (координата, значение).
    # indices - координаты ненулевых элементов (2D тензор)
    # values - значения в этих координатах
    # size - полный размер тензора
    print("\n2. torch.sparse_coo_tensor(indices, values, size, dtype=None, device=None)")
    indices = torch.tensor([[0, 1, 1], [2, 0, 2]])  # координаты ненулевых элементов
    values = torch.tensor([3, 4, 5], dtype=torch.float32)
    size = torch.Size([3, 3])
    sparse_tensor = torch.sparse_coo_tensor(indices, values, size)
    print(f"   Разреженный тензор (COO):\n{sparse_tensor}")
    print(f"   Плотное представление:\n{sparse_tensor.to_dense()}")

    # 3. torch.sparse_csr_tensor() - разреженный тензор CSR формата
    # CSR (Compressed Sparse Row) — формат хранения разреженных матриц.
    # crow_indices — индексы начала каждой строки в values
    # col_indices — номера столбцов для каждого значения
    # values — ненулевые значения
    # Правило:
    # crow[i] = начало i-ой строки в values
    # crow[i+1] - crow[i] = сколько элементов в i-ой строке

    # Пример наглядный:
    # [[0, 7, 0, 0],
    #  [1, 0, 9, 0],
    #  [0, 0, 0, 0],
    #  [4, 0, 6, 8]]
    # values = [7, 1, 9, 4, 6, 8] ← просто все значения по порядку
    # col = [1, 0, 2, 0, 2, 3] ← столбцы для каждого значения
    # crow = [0, 1, 3, 3, 6] ------- не [0, 1, 0, 3, 6]
    # crow[i] = сколько всего элементов до i-ой строки
    # Строка 0: 1 элемент → начинается с индекса 0
    # Строка 1: 2 элемента → начинается с индекса 1
    # Строка 2: 0 элементов → начинается с индекса 3 (1+2)
    # Строка 3: 3 элемента → начинается с индекса 3
    # Конец: всего 6 элементов → индекс 6
    print("\n3. torch.sparse_csr_tensor(crow_indices, col_indices, values, size, dtype=None, device=None)")
    crow = torch.tensor([0, 2, 3, 4])  # индексы начала строк
    col = torch.tensor([0, 2, 1, 0])  # индексы столбцов
    csr_values = torch.tensor([1, 2, 3, 4], dtype=torch.float32)
    csr_size = torch.Size([3, 3])
    csr_tensor = torch.sparse_csr_tensor(crow, col, csr_values, csr_size)
    print(f"   Разреженный тензор (CSR):\n{csr_tensor}")
    print(f"   Плотное представление:\n{csr_tensor.to_dense()}")

    # 4. torch.sparse_csc_tensor() - разреженный тензор CSC формата
    # CSC (Compressed Sparse Column) — столбцовый аналог CSR.
    # ccol_indices — индексы начала каждого столбца
    # row_indices — номера строк для каждого значения
    # values — ненулевые значения
    print("\n4. torch.sparse_csc_tensor(ccol_indices, row_indices, values, size, dtype=None, device=None)")
    ccol = torch.tensor([0, 2, 3, 4])  # индексы начала столбцов
    row = torch.tensor([0, 2, 1, 0])  # индексы строк
    csc_values = torch.tensor([1, 2, 3, 4], dtype=torch.float32)
    csc_size = torch.Size([3, 3])
    csc_tensor = torch.sparse_csc_tensor(ccol, row, csc_values, csc_size)
    print(f"   Разреженный тензор (CSC):\n{csc_tensor}")
    print(f"   Плотное представление:\n{csc_tensor.to_dense()}")

    # 5. torch.sparse_bsr_tensor() - блочно-строчный разреженный тензор
    # Эффективное хранение разреженных матриц с блочной структурой.
    # Разбивает матрицу на блоки (например, 2x2)
    # Хранит только ненулевые блоки в CSR-подобном формате
    print("\n5. torch.sparse_bsr_tensor(crow_indices, col_indices, values, size, dtype=None, device=None)")
    crow_bsr = torch.tensor([0, 1, 2])  # индексы начала строк блоков
    col_bsr = torch.tensor([0, 1])  # индексы столбцов блоков
    # Блоки 2x2
    blocks = torch.tensor([
        [[[1, 2], [3, 4]]],  # первый блок
        [[[5, 6], [7, 8]]]  # второй блок
    ], dtype=torch.float32)
    bsr_size = torch.Size([4, 4])  # итоговый размер
    bsr_tensor = torch.sparse_bsr_tensor(crow_bsr, col_bsr, blocks, bsr_size)
    print(f"   Блочно-строчный тензор (BSR):\n{bsr_tensor}")
    #print(f"   Плотное представление:\n{bsr_tensor.to_dense()}")

    # 6. torch.sparse_bsc_tensor() - блочно-столбцовый разреженный тензор
    # BSC (Block Sparse Column) — блочный аналог CSC.
    print("\n6. torch.sparse_bsc_tensor(ccol_indices, row_indices, values, size, dtype=None, device=None)")
    ccol_bsc = torch.tensor([0, 1, 2])  # индексы начала столбцов блоков
    row_bsc = torch.tensor([0, 1])  # индексы строк блоков
    bsc_size = torch.Size([4, 4])
    bsc_tensor = torch.sparse_bsc_tensor(ccol_bsc, row_bsc, blocks, bsc_size)
    print(f"   Блочно-столбцовый тензор (BSC):\n{bsc_tensor}")
    #print(f"   Плотное представление:\n{bsc_tensor.to_dense()}")

    # Производительность:
    # BSR быстрее для операций по строкам: A * x (матрица × вектор)
    # BSC быстрее для операций по столбцам: x^T * A (вектор × матрица)

    # Аналогия:
    # BSR = как книги на полке (сортировка по рядам-строкам)
    # BSC = как книги по авторам (сортировка по столбцам-авторам)

    # Обычно используют BSR — операции по строкам встречаются чаще. BSC нужен для специфичных задач.


    # 7. torch.as_tensor() - конвертация данных в тензор без копирования, если возможно.
    print("\n7. torch.as_tensor(data, dtype=None, device=None)")
    numpy_arr = numpy.array([1, 2, 3, 4])
    tensor_from_np = torch.as_tensor(numpy_arr)
    print(f"   Из numpy массива: {tensor_from_np}")
    print(f"   Разделяют память: {tensor_from_np.data_ptr() == torch.as_tensor(numpy_arr).data_ptr()}")
    # БЕЗ копирования (разделяют память)
    tensor1 = torch.as_tensor(numpy_arr)
    numpy_arr[0] = 99  # меняем numpy
    print(tensor1)  # [99, 2, 3] ← тензор тоже изменился!

    # С копированием (новая память)
    tensor2 = torch.tensor(numpy_arr)
    numpy_arr[1] = 999
    print(tensor2)  # [99, 2, 3] ← тензор НЕ изменился

    # 8. torch.asarray() - всегда создает новый тензор (копия)
    # Аналог numpy.asarray()
    # Гарантирует, что изменения оригинала не затронут тензор
    print("\n8. torch.asarray(data, dtype=None, device=None)")
    tensor_copy = torch.asarray(numpy_arr)
    print(f"   Всегда копия: {tensor_copy}")
    # Всегда КОПИЯ (новая память)
    tensor = torch.asarray(numpy_arr)
    numpy_arr[0] = 99  # меняем numpy
    print(tensor)  # [1, 2, 3] ← тензор НЕ изменился

    # Проверяем, что это разные объекты
    print(numpy_arr.__array_interface__['data'][0] == tensor.data_ptr())  # False

    # 9. torch.from_numpy() - конвертация numpy с разделением памяти
    # Создает тензор, который использует ту же память, что и numpy массив
    # Изменения в одном отражаются в другом
    # Работает только с numpy массивами
    print("\n9. torch.from_numpy(ndarray)")
    np_tensor = torch.from_numpy(numpy_arr)
    print(f"   Из numpy с разделением памяти: {np_tensor}")
    print(f"Одна память: {numpy_arr.__array_interface__['data'][0] == tensor.data_ptr()}")

    # СМОТРЕТЬ ВЫВОД!!!!!!!!!!!
    # Многие пункты без дополнительных примечаний, так как я думаю что тут и так все понятно и я не хочу ля-ля-ля
    # Я уверен, что вы уже на том этапе обучения, когда сходу можете понять суть по примеру, так что смотри в консоль:)

    # 10. torch.zeros() - тензор из нулей
    print("\n10. torch.zeros(*size, dtype=None, device=None, requires_grad=False)")
    zeros_2x3 = torch.zeros(2, 3, dtype=torch.int32)
    print(f"   Тензор нулей 2x3:\n{zeros_2x3}")

    # 11. torch.zeros_like() - нули с такими же параметрами как другой тензор
    print("\n11. torch.zeros_like(input, dtype=None, device=None, requires_grad=False)")
    zeros_like = torch.zeros_like(base_tensor)
    print(f"   Нули как base_tensor:\n{zeros_like}")

    # 12. torch.ones() - тензор из единиц
    print("\n12. torch.ones(*size, dtype=None, device=None, requires_grad=False)")
    ones_3x2 = torch.ones(3, 2, dtype=torch.float32)
    print(f"   Тензор единиц 3x2:\n{ones_3x2}")

    # 13. torch.ones_like() - единицы с такими же параметрами
    print("\n13. torch.ones_like(input, dtype=None, device=None, requires_grad=False)")
    ones_like = torch.ones_like(base_tensor)
    print(f"   Единицы как base_tensor:\n{ones_like}")

    # 14. torch.arange() - последовательность чисел
    # Создание последовательности чисел с заданным шагом.
    # Как работает:
    # start - начало (включительно)
    # end - конец (исключительно)
    # step - шаг
    print("\n14. torch.arange(start=0, end, step=1, dtype=None, device=None, requires_grad=False)")
    range_tensor = torch.arange(0, 10, 2)  # 0, 2, 4, 6, 8
    print(f"   Диапазон 0..10 с шагом 2: {range_tensor}")

    # 15. torch.range() - DEPRECATED (устаревший)
    print("\n15. torch.range(start=0, end, step=1) - УСТАРЕЛ!")
    print("   Вместо этого используйте torch.arange()")

    # 16. torch.linspace() - линейно распределенные значения
    # аналогично arange()
    print("\n16. torch.linspace(start, end, steps, dtype=None, device=None, requires_grad=False)")
    lin_tensor = torch.linspace(0, 1, 5)  # 5 чисел от 0 до 1 включительно
    print(f"   5 чисел от 0 до 1: {lin_tensor}")

    # 17. torch.logspace() - логарифмически распределенные значения
    # аналогично arange()
    # !!! base - основание логарифма (по умолчанию 10) - основание тоже можно изменить
    print("\n17. torch.logspace(start, end, steps, base=10.0, dtype=None, device=None, requires_grad=False)")
    log_tensor = torch.logspace(0, 2, 5)  # 10^0, 10^0.5, 10^1, 10^1.5, 10^2
    print(f"   5 чисел от 10^0 до 10^2: {log_tensor}")

    # 18. torch.eye() - единичная матрица
    print("\n18. torch.eye(n, m=None, dtype=None, device=None, requires_grad=False)")
    identity = torch.eye(3)  # единичная матрица 3x3
    print(f"   Единичная матрица 3x3:\n{identity}")

    # 19. torch.empty() - неинициализированный тензор (содержит мусор!)
    print("\n19. torch.empty(*size, dtype=None, device=None, requires_grad=False)")
    empty_tensor = torch.empty(2, 2)  # содержит случайные значения!
    print(f"   Неинициализированный тензор 2x2 (мусор):\n{empty_tensor}")

    # 20. torch.empty_like() - неинициализированный, как другой тензор
    print("\n20. torch.empty_like(input, dtype=None, device=None, requires_grad=False)")
    empty_like = torch.empty_like(base_tensor)
    print(f"   Неинициализированный как base_tensor:\n{empty_like}")

    # 21. torch.empty_strided() - неинициализированный с заданными страйдами
    # Страйды (strides) — шаги в памяти для перемещения по измерениям тензора.
    # Количество байтов (или элементов) для перехода к следующему элементу по каждому измерению.
    print("\n21. torch.empty_strided(size, stride, dtype=None, device=None, requires_grad=False)")
    tensor = torch.arange(12).reshape(3, 4)
    # [[ 0,  1,  2,  3],
    #  [ 4,  5,  6,  7],
    #  [ 8,  9, 10, 11]]
    print(tensor.stride())  # (4, 1)
    # По измерению 0 (строкам): шаг 4 элемента → tensor[1,0] это 4-й элемент (счет идет с нуля не забываем об этом)
    # По измерению 1 (столбцам): шаг 1 элемент → tensor[0,1] это следующий элемент
    size = torch.Size([2, 3])
    stride = torch.Size([3, 1])  # стандартные страйды для 2x3
    strided_tensor = torch.empty_strided(size, stride)
    print(f"   Неинициализированный с заданными страйдами:\n{strided_tensor}")

    # 22. torch.full() - тензор заполненный одним значением
    print("\n22. torch.full(size, fill_value, dtype=None, device=None, requires_grad=False)")
    full_tensor = torch.full((2, 3), 3.14, dtype=torch.float32)
    print(f"   Тензор 2x3 заполненный значением 3.14:\n{full_tensor}")

    # 23. torch.full_like() - заполненный одним значением, как другой тензор
    print("\n23. torch.full_like(input, fill_value, dtype=None, device=None, requires_grad=False)")
    full_like = torch.full_like(base_tensor, 99)
    print(f"   Заполненный 99 как base_tensor:\n{full_like}")




    # 24. torch.quantize_per_tensor() - квантованный тензор (per tensor)
    # Квантование тензора — сжатие float32 в int8 для ускорения и экономии памяти.
    # Четыре на латинском — это "quattuor", кванты - 4, ну ты понял_/а 32/8=4.
    # ахахха попался/ась, "Квантование" = разбиение непрерывного диапазона на дискретные порции (кванты).
    # С латинского "quantus", что означает «сколько» или «сколько большое». В физике оно было введено в 1900 году
    # Максом Планком для обозначения неделимой порции энергии или другой величины. Учи физику и не будь наивн(ым)/(ой)
    print("\n24. torch.quantize_per_tensor(input, scale, zero_point, dtype)")
    # scale - масштабный коэффициент
    # zero_point - смещение нуля
    # dtype - целевой тип (torch.qint8, torch.quint8)
    # Формула: quantized = round(input / scale) + zero_point
    if hasattr(torch, 'quantize_per_tensor'):  # Проверяем доступность
        float_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0])
        scale = 0.1
        zero_point = 0
        quantized = torch.quantize_per_tensor(float_tensor, scale, zero_point, torch.qint8)
        print(f"   Квантованный тензор (scale={scale}): {quantized}")
        print(f"   int_repr: {quantized.int_repr()}")
    else:
        print("   Квантование не доступно в этой версии PyTorch")

    # 25. torch.quantize_per_channel() - квантование по каналам
    print("\n25. torch.quantize_per_channel(input, scales, zero_points, axis, dtype)")
    # Квантование с разными параметрами для каждого канала (слоя).
    # scales - масштабы для каждого канала
    # zero_points - смещения для каждого канала
    # axis - по какому измерению квантовать
    # Используется: В сверточных сетях (разные масштабы активаций по каналам).

    # Тензор 2x3 (2 канала, 3 элемента в каждом)
    input = torch.tensor([[1.0, 2.0, 3.0],
                          [4.0, 5.0, 6.0]])

    # Разные параметры для каждого канала
    scales = torch.tensor([0.1, 0.2])  # канал 0: scale=0.1, канал 1: scale=0.2
    zero_points = torch.tensor([10, 20])  # разные смещения
    axis = 0  # квантовать по первому измерению (каналам)

    quantized = torch.quantize_per_channel(
        input, scales, zero_points, axis, torch.qint8
    )
    # Канал 0: (1.0/0.1)+10 = 20
    # Канал 1: (4.0/0.2)+20 = 40

    if hasattr(torch, 'quantize_per_channel'):
        per_channel_tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        scales = torch.tensor([0.1, 0.2])
        zero_points = torch.tensor([0, 0])
        axis = 1  # квантование по второму измерению
        quantized_channel = torch.quantize_per_channel(per_channel_tensor, scales, zero_points, axis, torch.qint8)
        print(f"   По-канальное квантование: {quantized_channel}")
    else:
        print("   По-канальное квантование не доступно")

    # 26. torch.complex() - комплексный тензор из реальной и мнимой частей
    print("\n26. torch.complex(real, imag)")
    real_part = torch.tensor([11.0, 7.0], dtype=torch.float32)
    imag_part = torch.tensor([3.0, 4.0], dtype=torch.float32)
    complex_t = torch.complex(real_part, imag_part)
    print(f"   Комплексный тензор: {complex_t}")
    print(f"   Действительная часть: {complex_t.real}")
    print(f"   Мнимая часть: {complex_t.imag}")

    # 27. torch.polar() - комплексный тензор из амплитуды и фазы
    # Создание комплексного числа в полярных координатах.
    # ОООООООХХХХХ, ну что сказать...
    # если у тебя слабая мат база, то сочувствую(
    # я не смогу кратко объяснить, что это за координаты такие и как их использовать
    # запомни правило: если ты не знаешь, что такое полярная система координат -- то тебе и не нужно это использовать
    # чтобы отдаленно понимать о чем тут речь, то к полярной системе координат мы переходим, чтобы упростить решение
    # задач, где положение объектов лучше описывается расстоянием и углом, чем координатами x и y.
    # мы от x и y переходим к синусам и косинусам (иногда легче описывать перемещение тел именно так)
    print("\n27. torch.polar(abs, angle)")
    # abs - модуль (амплитуда, радиус)
    # angle - аргумент (фаза, угол в радианах)
    # Возвращает abs * (cos(angle) + i*sin(angle))
    # Формула: z = r * (cos(θ) + i*sin(θ)) = r * e^(iθ)
    abs_val = torch.tensor([1.0, 2.0])  # амплитуда
    angle_val = torch.tensor([0, torch.pi / 2])  # фаза
    polar_tensor = torch.polar(abs_val, angle_val)
    print(f"   Полярное представление: {polar_tensor}")
    print(f"   abs: {abs_val}, angle: {angle_val}")

    # 28. torch.heaviside() - функция Хевисайда
    #        { values, если input == 0
    # H(x) = { 0, если input < 0
    #        { 1, если input > 0
    # Используется: В физике, обработке сигналов, активационных функциях.
    print("\n28. torch.heaviside(input, values)")
    input_tensor = torch.tensor([-2.0, -1.0, 0.0, 1.0, 2.0])
    values = torch.tensor([0.5])  # значение в точке 0
    # [-2.0, -1.0, 0.0, 1.0, 2.0] → [0.0, 0.0, 0.5, 1.0, 1.0]
    heaviside_result = torch.heaviside(input_tensor, values)
    print(f"   Хевисайд для {input_tensor}: {heaviside_result}")

    # 29. torch.as_strided() - создание вида тензора с заданными страйдами
    print("\n29. torch.as_strided(input, size, stride, storage_offset=0)")
    # input - исходный тензор
    # size - новая форма
    # stride - новые страйды
    # storage_offset - смещение в памяти
    base = torch.arange(10)  # [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
    new_size = torch.Size([2, 3])  # новая форма 2x3
    new_stride = torch.Size([2, 1])  # нестандартные страйды

    strided_view = torch.as_strided(base, size=new_size, stride=new_stride)
    print(f"   Исходный тензор: {base}")
    print(f"   as_strided вид 2x3:\n{strided_view}")
    print(f"   Разделяют память: {base.data_ptr() == strided_view.data_ptr()}")
    #!!!! Внимание: опасно - можно выходить за границы памяти!

    # 30. torch.from_file() - загрузка тензора из файла (экспериментальный)
    print("\n30. torch.from_file(filename, shared=False, size=0) - ЭКСПЕРИМЕНТАЛЬНЫЙ")
    # закоменчено чтобы не делать лишние импорты, вам советую раскомментировать и посмотреть, что это правда работает
    # я не вру, там реально работает все
    '''
    import tempfile
    import os

    # Создаем временный файл с данными
    with tempfile.NamedTemporaryFile(delete=False, suffix='.tensor') as tmp:
        filename = tmp.name
        # Записываем данные
        data_to_save = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
        tmp.write(data_to_save.numpy().tobytes())

    try:
        # Читаем из файла
        file_tensor = torch.from_file(filename, shared=False, size=4)
        print(f"   Загружено из файла: {file_tensor}")
    except Exception as e:
        print(f"   Ошибка загрузки: {e}")
    finally:
        # Удаляем временный файл
        os.unlink(filename)
    '''

    # 31. torch.from_dlpack() - конвертация из DLPack формата (межбиблиотечный стандарт)
    print("\n31. torch.from_dlpack(dlpack) - конвертация из DLPack")
    # Принимает DLPack капсулу (capsule)
    # Создает тензор PyTorch без копирования данных
    '''
    try:
        # Для демонстрации создадим DLPack-совместимый тензор через numpy
        import numpy as np
        import torch.utils.dlpack as dlpack

        np_array = np.array([1, 2, 3, 4], dtype=np.float32)
        # Конвертируем numpy -> tensor -> dlpack -> tensor
        temp_tensor = torch.from_numpy(np_array)
        dlpack_capsule = dlpack.to_dlpack(temp_tensor)
        from_dlpack_tensor = torch.from_dlpack(dlpack_capsule)

        print(f"   Из DLPack: {from_dlpack_tensor}")
        print(f"   Разделяют память: {temp_tensor.data_ptr() == from_dlpack_tensor.data_ptr()}")
    except Exception as e:
        print(f"   DLPack не доступен: {e}")
    '''

    # 32. torch.frombuffer() - создание тензора из буфера
    print("\n32. torch.frombuffer(buffer, dtype, count=-1, offset=0)")
    # Создание тензора напрямую из байтового буфера.
    # buffer - bytes, bytearray, memoryview
    # dtype - тип данных для интерпретации байтов
    # count - количество элементов (-1 = автоматически)
    # offset - смещение в байтах

    # Пример с bytes буфером
    # для этого нужно понимать принцип работы с памятью
    byte_buffer = b'\x00\x00\x80?\x00\x00\x00@\x00\x00@@\x00\x00\x80@'  # float32: 1.0, 2.0, 3.0, 4.0
    buffer_tensor = torch.frombuffer(byte_buffer, dtype=torch.float32)
    print(f"   Из bytes буфера: {buffer_tensor}")

    # Пример с memoryview
    np_buffer = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    memory_tensor = torch.frombuffer(np_buffer, dtype=torch.float32)
    print(f"   Из numpy буфера: {memory_tensor}")
    print(
        f"   Разделяют память: {memory_tensor.data_ptr() == torch.frombuffer(np_buffer, dtype=torch.float32).data_ptr()}")

    # 33. torch.dequantize() - деквантование тензора
    print("\n33. torch.dequantize(tensor) - деквантование квантованного тензора")
    # Преобразование квантованного тензора обратно в float.
    # dequantized = (quantized - zero_point) * scale
    # Используется: Для проверки квантования, отладки, инференса на CPU после квантования.
    # можно не обращать внимание вряд ли вам понадобитсся на начальном этапе

    if hasattr(torch, 'quantize_per_tensor'):
        try:
            # Создаем квантованный тензор
            original = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
            scale = 0.1
            zero_point = 10
            quantized = torch.quantize_per_tensor(original, scale, zero_point, torch.quint8)

            # Деквантуем обратно
            dequantized = torch.dequantize(quantized)

            print(f"   Оригинальный: {original}")
            print(f"   Квантованный: {quantized}")
            print(f"   Деквантованный: {dequantized}")
            print(f"   Погрешность: {torch.max(torch.abs(original - dequantized))}")
        except Exception as e:
            print(f"   Ошибка квантования/деквантования: {e}")
    else:
        print("   Квантование не поддерживается")

    # Вернем настройки печати к стандартным
    torch.set_printoptions()


def demonstrate_indexing_slicing_ops():
    print("\n" + "=" * 70)
    print("ИНДЕКСАЦИЯ, СРЕЗЫ, ОБЪЕДИНЕНИЕ, ИЗМЕНЕНИЕ (Indexing, Slicing, Joining, Mutating Ops)")
    print("=" * 70)

    # Базовый тензор для демонстрации
    base_tensor = torch.arange(12).reshape(3, 4)
    print("Базовый тензор 3x4:")
    print(base_tensor)
    # [[ 0,  1,  2,  3],
    #  [ 4,  5,  6,  7],
    #  [ 8,  9, 10, 11]]

    # 1. torch.cat() - конкатенация тензоров по измерению
    print("\n1. torch.cat(tensors, dim=0, out=None)")
    t1 = torch.tensor([[1, 2], [3, 4]])
    t2 = torch.tensor([[5, 6], [7, 8]])

    cat_dim0 = torch.cat([t1, t2], dim=0)  # по строкам
    print(f"   Конкатенация по dim=0:\n{cat_dim0}")

    cat_dim1 = torch.cat([t1, t2], dim=1)  # по столбцам
    print(f"   Конкатенация по dim=1:\n{cat_dim1}")

    # 2. torch.concat() - алиас для torch.cat()
    # tensors - список тензоров для конкатенации
    # dim - измерение для конкатенации (по умолчанию 0)
    # out - выходной тензор (опционально)
    # Разницы нет - можно использовать любой. Обычно используют torch.cat() как основной.
    print("\n2. torch.concat() - алиас torch.cat()")
    concat_result = torch.concat([t1, t2], dim=0)
    print(f"   Алиас работает идентично:\n{concat_result}")

    # 3. torch.concatenate() - ещё один алиас
    # Конкатенация тензоров (то же самое что torch.cat() и torch.concat())
    print("\n3. torch.concatenate() - ещё один алиас")
    # torch.cat() - оригинальный метод PyTorch
    # torch.concat() - краткая форма (как в других языках)
    # torch.concatenate() - совместимость с NumPy (np.concatenate)

    # 4. torch.stack() - создание нового измерения
    # stack добавляет НОВОЕ измерение (в отличие от cat)
    # cat: объединяет по существующему измерению
    # stack: создает новое измерение
    print("\n4. torch.stack(tensors, dim=0, out=None)")
    stack_dim0 = torch.stack([t1, t2], dim=0)  # shape: [2, 2, 2]
    print(f"   stack dim=0 shape: {stack_dim0.shape}")

    stack_dim2 = torch.stack([t1, t2], dim=2)  # shape: [2, 2, 2]
    print(f"   stack dim=2 shape: {stack_dim2.shape}")

    # 5. torch.vstack() - вертикальное объединение тензоров (по строкам)
    print("\n5. torch.vstack(tensors)")
    vstack_result = torch.vstack([t1, t2])  # эквивалент cat(dim=0)
    print(f"   vstack (вертикально):\n{vstack_result}")

    # 6. torch.hstack() - горизонтальное объединение тензоров (по столбцам)
    print("\n6. torch.hstack(tensors)")
    hstack_result = torch.hstack([t1, t2])  # эквивалент cat(dim=1)
    print(f"   hstack (горизонтально):\n{hstack_result}")

    # 7. torch.dstack() - стопка по глубине (третье измерение)
    print("\n7. torch.dstack(tensors)")
    # Пример 1: 2D тензоры (добавляет третье измерение)
    img_red = torch.tensor([[1, 2], [3, 4]])  # "красный" канал 2x2
    img_green = torch.tensor([[5, 6], [7, 8]])  # "зеленый" канал 2x2
    img_blue = torch.tensor([[9, 10], [11, 12]])  # "синий" канал 2x2

    rgb_image = torch.dstack([img_red, img_green, img_blue])
    # shape: [2, 2, 3]  # 2 высота, 2 ширина, 3 канала
    # [[[1, 5, 9],   [2, 6, 10]],
    #  [[3, 7, 11],  [4, 8, 12]]]
    print(f"   dstack:\n{rgb_image}")

    # 8. torch.column_stack() - стопка столбцов
    # Объединение 1D или 2D тензоров как столбцы матрицы.
    print("\n8. torch.column_stack(tensors)")
    col1 = torch.tensor([1, 2, 3])
    col2 = torch.tensor([4, 5, 6])
    column_result = torch.column_stack([col1, col2])  # [[1, 4], [2, 5], [3, 6]]
    print(f"   column_stack:\n{column_result}")

    # 9. torch.row_stack() - стопка строк (то же самое что vstack).
    # row_stack явно описывает что происходит: тензоры становятся строками результата. Но технически идентично vstack.
    print("\n9. torch.row_stack(tensors) - алиас vstack")

    # 10. torch.tensor_split() - разбиение тензора
    print("\n10. torch.tensor_split(input, indices_or_sections, dim=0)")
    tensor_to_split = torch.arange(10)

    # Разбить на 3 части
    split_3 = torch.tensor_split(tensor_to_split, 3)
    print(f"   Разбить 10 элементов на 3 части: {[t.tolist() for t in split_3]}")

    # Разбить по индексам
    split_indices = torch.tensor_split(tensor_to_split, [3, 7])
    print(f"   Разбить по индексам [3, 7]: {[t.tolist() for t in split_indices]}")

    # 11. torch.split() - разбиение на части равного размера
    print("\n11. torch.split(tensor, split_size_or_sections, dim=0)")
    split_equal = torch.split(tensor_to_split, 3)  # части по 3 элемента
    print(f"   split по 3 элемента: {[t.tolist() for t in split_equal]}")

    # 12. torch.chunk() - разбиение на N частей
    # для потоков и процессов чаще всего
    print("\n12. torch.chunk(input, chunks, dim=0)")
    chunks = torch.chunk(tensor_to_split, 4)  # 4 части (последняя меньше)
    print(f"   chunk на 4 части: {[t.tolist() for t in chunks]}")

    # 13. torch.unsqueeze() - добавление измерения размерности 1
    print("\n13. torch.unsqueeze(input, dim)")
    # Вектор 3 элемента
    vector = torch.tensor([1, 2, 3])  # shape: [3]

    # Добавляем измерение в начало
    batch_vector = torch.unsqueeze(vector, 0)  # shape: [1, 3]
    # [[1, 2, 3]] - теперь это матрица 1x3

    # Добавляем измерение в конец
    column_vector = torch.unsqueeze(vector, 1)  # shape: [3, 1]
    # [[1],
    #  [2],
    #  [3]] - вектор-столбец
    unsqueeze_dim0 = torch.unsqueeze(vector, 0)  # shape: [1, 3]
    unsqueeze_dim1 = torch.unsqueeze(vector, 1)  # shape: [3, 1]
    print(f"   Исходный shape: {vector.shape}")
    print(f"   unsqueeze dim=0: {unsqueeze_dim0.shape}")
    print(f"   unsqueeze dim=1: {unsqueeze_dim1.shape}")

    # 14. torch.reshape() - изменение формы
    # Изменение формы тензора с возможностью копирования.
    print("\n14. torch.reshape(input, shape)")
    original = torch.arange(6)  # [0, 1, 2, 3, 4, 5]
    reshaped = torch.reshape(original, (2, 3))
    print(f"   reshape (6,) -> (2,3):\n{reshaped}")

    # 15. torch.squeeze() - удаление измерений размерности 1
    print("\n15. torch.squeeze(input, dim=None)")
    tensor_with_ones = torch.randn(1, 3, 1, 4, 1)
    squeezed_all = torch.squeeze(tensor_with_ones)  # shape: [3, 4]
    squeezed_dim2 = torch.squeeze(tensor_with_ones, 2)  # удалить только dim=2
    print(f"   Исходный shape: {tensor_with_ones.shape}")
    print(f"   squeeze() все: {squeezed_all.shape}")
    print(f"   squeeze(dim=2): {squeezed_dim2.shape}")

    # 16. torch.t() - транспонирование 2D тензора
    print("\n16. torch.t(input)")
    matrix = torch.tensor([[1, 2, 3], [4, 5, 6]])
    transposed = torch.t(matrix)
    print(f"   Исходный 2x3:\n{matrix}")
    print(f"   Транспонированный 3x2:\n{transposed}")

    # 17. torch.transpose() - транспонирование указанных измерений
    print("\n17. torch.transpose(input, dim0, dim1)")
    tensor_3d = torch.randn(2, 3, 4)
    transposed_3d = torch.transpose(tensor_3d, 0, 2)  # shape: [4, 3, 2]
    print(f"   transpose dim0 и dim2: {tensor_3d.shape} -> {transposed_3d.shape}")

    # 18. torch.swapdims() / torch.swapaxes() - обмен измерений
    # swapaxes() - устаревший, но работает
    # Рекомендуется использовать swapdims() для ясности
    # Все три делают одно и то же для двух измерений
    print("\n18. torch.swapdims(input, dim0, dim1)")
    swapped = torch.swapdims(tensor_3d, 0, 1)  # shape: [3, 2, 4]
    print(f"   swapdims 0 и 1: {tensor_3d.shape} -> {swapped.shape}")

    # 19. torch.permute() - перестановка измерений
    # можно переставить ВСЕ измерения
    print("\n19. torch.permute(input, dims)")
    permuted = torch.permute(tensor_3d, (2, 0, 1))  # shape: [4, 2, 3]
    print(f"   permute (2,0,1): {tensor_3d.shape} -> {permuted.shape}")

    # 20. torch.movedim() - перемещение измерения
    # Переместить измерение(я) в другую позицию, сохраняя порядок остальных.
    print("\n20. torch.movedim(input, source, destination)")
    moved = torch.movedim(tensor_3d, 0, 2)  # переместить dim0 в позицию dim2
    print(f"   movedim 0->2: {tensor_3d.shape} -> {moved.shape}")

    # 21. torch.gather() - сбор элементов по индексам
    print("\n21. torch.gather(input, dim, index, sparse_grad=False)")
    # Исходный тензор
    data = torch.tensor([[10, 20, 30],
                         [40, 50, 60],
                         [70, 80, 90]])  # 3x3

    # Индексы для сбора (должны иметь ту же форму что результат)
    indices = torch.tensor([[0, 1, 0],  # в строке 0: столбцы 0,1,0
                            [1, 2, 1],  # в строке 1: столбцы 1,2,1
                            [2, 0, 2]])  # в строке 2: столбцы 2,0,2

    # Собираем по столбцам (dim=1)
    result = torch.gather(data, dim=1, index=indices)
    # [[10, 20, 10],   # data[0,[0,1,0]] = [10,20,10]
    #  [50, 60, 50],   # data[1,[1,2,1]] = [50,60,50]
    #  [90, 70, 90]]   # data[2,[2,0,2]] = [90,70,90]
    data = torch.tensor([[1, 2, 3], [4, 5, 6]])
    indices = torch.tensor([[0, 1, 0], [1, 0, 1]])
    gathered = torch.gather(data, 1, indices)  # собрать по столбцам
    print(f"   data:\n{data}")
    print(f"   indices:\n{indices}")
    print(f"   gather по dim=1:\n{gathered}")

    # 22. torch.take() - выравнивание и взятие по индексам
    # выравнивает тензор в 1D и выбирает элементы по плоским индексам.
    print("\n22. torch.take(input, index)")
    flat_indices = torch.tensor([0, 4, 2, 3])
    taken = torch.take(base_tensor, flat_indices)
    print(f"   take индексы {flat_indices}: {taken}")

    # 23. torch.take_along_dim() - взятие вдоль измерения
    print("\n23. torch.take_along_dim(input, indices, dim)")
    # Индексы должны иметь ту же форму, что и input, кроме измерений dim
    indices_along = torch.tensor([[0, 1, 0, 2],
                                  [1, 0, 2, 1],
                                  [0, 2, 1, 0]])  # 3x4 как base_tensor

    taken_along = torch.take_along_dim(base_tensor, indices_along, dim=1)
    print(f"   base_tensor:\n{base_tensor}")
    print(f"   indices_along:\n{indices_along}")
    print(f"   take_along_dim (по столбцам):\n{taken_along}")
    # Элементы выбираются по индексам в каждой строке

    # 24. torch.index_select() - выбор по индексам измерения
    print("\n24. torch.index_select(input, dim, index)")
    selected = torch.index_select(base_tensor, 0, torch.tensor([0, 2]))
    print(f"   index_select строк 0 и 2:\n{selected}")

    # 25. torch.masked_select() - выбор по маске
    print("\n25. torch.masked_select(input, mask)")
    mask = base_tensor > 5
    masked = torch.masked_select(base_tensor, mask)
    print(f"   mask (элементы > 5): {mask}")
    print(f"   masked_select: {masked}")

    # 26. torch.narrow() - сужение по измерению
    print("\n26. torch.narrow(input, dim, start, length)")
    narrowed = torch.narrow(base_tensor, 1, 1, 2)  # столбцы 1 и 2
    print(f"   narrow по столбцам 1-2:\n{narrowed}")

    # 27. torch.scatter() - рассеивание по индексам
    print("\n27. torch.scatter(input, dim, index, src)")
    # torch.scatter(input, dim, index, src) — запись значений из src в input по указанным индексам.
    # Обратная операция к gather. Распределяет значения из src в input по позициям index.
    src = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.float32)
    scatter_indices = torch.tensor([[0, 1, 0], [1, 0, 1]])

    # Создаем матрицу того же типа, что и src
    scattered = torch.zeros(2, 3, dtype=torch.float32).scatter(1, scatter_indices, src)

    print(f"   src:\n{src}")
    print(f"   indices:\n{scatter_indices}")
    print(f"   zeros.scatter(dim=1, indices, src):\n{scattered}")

    # Объяснение: для каждой позиции (i,j):
    # scattered[i, indices[i,j]] = src[i,j]
    # строка 0: scattered[0,0]=10, scattered[0,1]=20, scattered[0,0]=30 (перезапись!)
    # строка 1: scattered[1,1]=40, scattered[1,0]=50, scattered[1,1]=60 (перезапись!)

    # 28. torch.scatter_add() - рассеивание с суммированием
    print("\n28. torch.scatter_add(input, dim, index, src)")
    # scatter с явным суммированием при совпадении индексов.
    # Для чего:
    # Распределить значения из src в input по индексам index, суммируя если индексы совпадают.
    #input = torch.zeros(3, 5, dtype=torch.int32)
    #src = torch.tensor([[10, 20, 30], [40, 50, 60]])
    #index = torch.tensor([[0, 2, 0], [1, 1, 2]])  # индексы 0 и 1 повторяются

    #result = torch.scatter_add(input, 1, index, src)
    # [[40, 0, 20, 0, 0],   # 10+30=40 в index[0,0]=0, 20 в index[0,2]=2
    #  [0, 90, 60, 0, 0],   # 40+50=90 в index[1,1]=1, 60 в index[1,2]=2
    #  [0, 0, 0, 0, 0]]

    # 29. torch.scatter_reduce() - рассеивание с редукцией
    print("\n29. torch.scatter_reduce(input, dim, index, src, reduce)")
    # torch.scatter_reduce(input, dim, index, src, reduce) — расширенный scatter с выбором операции редукции.
    # Для чего:
    # Scatter с выбором как обрабатывать совпадающие индексы: 'sum', 'prod', 'mean', 'amin', 'amax'.
    # Параметры reduce:
    # 'sum' — сумма (как scatter_add)
    # 'prod' — произведение
    # 'mean' — среднее
    # 'amin' — минимум
    # 'amax' — максимум

    input = torch.zeros(3, 5, dtype=torch.float32)
    src = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.float32)
    index = torch.tensor([[0, 0, 2], [1, 1, 2]])

    # Сумма
    sum_result = torch.scatter_reduce(input, 1, index, src, 'sum')
    # [[3, 0, 3, 0, 0],  # 1+2=3 в index[0,0], 3 в index[0,2]
    #  [0, 9, 6, 0, 0],  # 4+5=9 в index[1,1], 6 в index[1,2]
    #  [0, 0, 0, 0, 0]]

    # Среднее
    mean_result = torch.scatter_reduce(input.clone(), 1, index, src, 'mean')
    # [[1.5, 0, 3, 0, 0],  # (1+2)/2=1.5 в index[0,0], 3 в index[0,2]
    #  [0, 4.5, 6, 0, 0],  # (4+5)/2=4.5 в index[1,1], 6 в index[1,2]
    #  [0, 0, 0, 0, 0]]

    # Максимум
    max_result = torch.scatter_reduce(input.clone(), 1, index, src, 'amax')
    # [[2, 0, 3, 0, 0],  # max(1,2)=2 в index[0,0], 3 в index[0,2]
    #  [0, 5, 6, 0, 0],  # max(4,5)=5 в index[1,1], 6 в index[1,2]
    #  [0, 0, 0, 0, 0]]

    # 30. torch.unbind() - разбивает тензор по измерению на кортеж срезов.
    # Для чего:
    # Получить все срезы тензора вдоль указанного измерения как отдельные тензоры.
    print("\n30. torch.unbind(input, dim=0)")
    unbound = torch.unbind(base_tensor, dim=0)
    print(f"   unbind по строкам: {[t.tolist() for t in unbound]}")

    # 31. torch.adjoint() - сопряженное и транспонированное представление
    print("\n31. torch.adjoint(input)")
    # Возвращает вид тензора с комплексным сопряжением и транспонированием последних двух измерений
    complex_matrix = torch.complex(
        torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
        torch.tensor([[5.0, 6.0], [7.0, 8.0]])
    )
    adjoint_matrix = torch.adjoint(complex_matrix)
    print(f"   Комплексная матрица:\n{complex_matrix}")
    print(f"   Adjoint (сопряженная + транспонированная):\n{adjoint_matrix}")

    # 32. torch.argwhere() - индексы ненулевых элементов
    print("\n32. torch.argwhere(input)")
    sparse_tensor = torch.tensor([[0, 1, 0], [2, 0, 3], [0, 0, 4]])
    nonzero_indices = torch.argwhere(sparse_tensor)
    print(f"   Тензор:\n{sparse_tensor}")
    print(f"   Индексы ненулевых элементов:\n{nonzero_indices}")

    # 33. torch.dsplit() - разделение по глубине (третье измерение)
    print("\n33. torch.dsplit(input, indices_or_sections)")
    depth_tensor = torch.arange(24).reshape(2, 3, 4)  # [batch, rows, depth]
    depth_split = torch.dsplit(depth_tensor, 2)  # разделить глубину на 2 части
    print(f"   Тензор формы: {depth_tensor.shape}")
    print(f"   dsplit на 2 части по глубине: shapes {[t.shape for t in depth_split]}")

    # 34. torch.hsplit() - горизонтальное разделение
    print("\n34. torch.hsplit(input, indices_or_sections)")
    wide_tensor = torch.arange(12).reshape(3, 4)
    hsplit_result = torch.hsplit(wide_tensor, 2)  # разделить на 2 части по столбцам
    print(f"   hsplit на 2 части по столбцам: shapes {[t.shape for t in hsplit_result]}")

    # 35. torch.vsplit() - вертикальное разделение
    print("\n35. torch.vsplit(input, indices_or_sections)")
    tall_tensor = torch.arange(12).reshape(4, 3)
    vsplit_result = torch.vsplit(tall_tensor, 2)  # разделить на 2 части по строкам
    print(f"   vsplit на 2 части по строкам: shapes {[t.shape for t in vsplit_result]}")

    # 36. torch.index_add() - добавление по индексам
    print("\n36. torch.index_add(input, dim, index, source)")
    # — добавляет элементы из source в input по указанным индексам.
    base = torch.zeros(3, 4, dtype=torch.float32)
    indices = torch.tensor([0, 2])  # добавляем к строкам 0 и 2
    source = torch.tensor([[1, 2, 3, 4],  # добавить к строке 0
                           [5, 6, 7, 8]],  # добавить к строке 2
                          dtype=torch.float32)

    # Количество индексов должно совпадать с размером source по измерению dim
    # indices.shape[0] == source.shape[dim]
    print(f"   indices: {indices} (длина {len(indices)})")
    print(f"   source shape: {source.shape} (по dim=0 размер {source.shape[0]})")

    index_add_result = torch.index_add(base, 0, indices, source)
    print(f"   index_add по строкам:\n{index_add_result}")
    # [[1, 2, 3, 4],   # строка 0: 0 + [1,2,3,4]
    #  [0, 0, 0, 0],   # строка 1: не изменялась
    #  [5, 6, 7, 8]]   # строка 2: 0 + [5,6,7,8]

    # 37. torch.index_copy() - копирование по индексам
    print("\n37. torch.index_copy(input, dim, index, source)")
    base_copy = torch.zeros(3, 4, dtype=torch.float32)
    index_copy_result = torch.index_copy(base_copy, 0, indices, source)
    print(f"   index_copy по строкам:\n{index_copy_result}")

    # 38. torch.index_reduce() - редукция по индексам
    # редукция (сумма/произведение/мин/макс/среднее) элементов по индексам.
    # Параметры reduce:
    # 'sum' — сумма элементов
    # 'prod' — произведение
    # 'mean' — среднее
    # 'amin' — минимум
    # 'amax' — максимум
    print("\n38. torch.index_reduce(input, dim, index, source, reduce, include_self=True)")
    if hasattr(torch, 'index_reduce'):
        base_reduce = torch.ones(3, 4, dtype=torch.float32) * 10
        index_reduce_result = torch.index_reduce(base_reduce, 0, indices, source, 'prod')
        print(f"   index_reduce с умножением:\n{index_reduce_result}")
    else:
        print(f"   index_reduce не доступен в этой версии PyTorch")

    # 39. torch.narrow_copy() - копирование суженного тензора
    print("\n39. torch.narrow_copy(input, dim, start, length)")
    narrow_copy_result = torch.narrow_copy(base_tensor, 1, 1, 2)
    print(f"   narrow_copy (создает копию):\n{narrow_copy_result}")

    # 40. torch.nonzero() - индексы ненулевых элементов (алиас argwhere)
    print("\n40. torch.nonzero(input, *, as_tuple=False)")
    nonzero_result = torch.nonzero(sparse_tensor)
    print(f"   nonzero (индексы ненулевых):\n{nonzero_result}")

    # 41. torch.select() - выбор среза по измерению
    print("\n41. torch.select(input, dim, index)")
    select_result = torch.select(base_tensor, 0, 1)  # вторая строка
    print(f"   select строки 1: {select_result}")

    # 42. torch.diagonal_scatter() - рассеивание по диагонали
    print("\n42. torch.diagonal_scatter(input, src, offset=0, dim1=0, dim2=1)")
    matrix = torch.zeros(3, 3, dtype=torch.float32)
    diag_values = torch.tensor([1.0, 2.0, 3.0])
    diag_scatter = torch.diagonal_scatter(matrix, diag_values)
    print(f"   diagonal_scatter:\n{diag_scatter}")

    # 43. torch.select_scatter() - рассеивание выбора
    print("\n43. torch.select_scatter(input, src, dim, index)")
    base_scatter = torch.zeros(3, 4, dtype=torch.float32)
    src_row = torch.tensor([10.0, 20.0, 30.0, 40.0])
    select_scatter_result = torch.select_scatter(base_scatter, src_row, 0, 1)
    print(f"   select_scatter (вставить строку):\n{select_scatter_result}")

    # 44. torch.slice_scatter() - рассеивание среза
    print("\n44. torch.slice_scatter(input, src, dim=0, start=None, end=None, step=1)")
    base_slice = torch.zeros(3, 4, dtype=torch.float32)
    slice_src = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
    slice_scatter_result = torch.slice_scatter(base_slice, slice_src, 0, 1, 3)
    print(f"   slice_scatter (вставить срез):\n{slice_scatter_result}")

    # 45. torch.segment_reduce() - редукция сегментов
    # редукция последовательных сегментов тензора.
    # Параметры:
    # data — входной тензор
    # reduce — операция: 'sum', 'mean', 'max', 'min', 'prod'
    # lengths — длины сегментов
    # indices — индексы сегментов для каждого элемента
    # axis — ось для редукции
    print("\n45. torch.segment_reduce(data, reduce, lengths=None, indices=None, offsets=None, axis=0, unsafe=False)")
    if hasattr(torch, 'segment_reduce'):
        data = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
        lengths = torch.tensor([2, 3])  # два сегмента: первые 2 и последние 3 элемента
        segment_result = torch.segment_reduce(data, 'sum', lengths=lengths)
        print(f"   segment_reduce с суммированием: {segment_result}")
    else:
        print(f"   segment_reduce не доступен в этой версии PyTorch")

    # 46. torch.tile() - повторение тензора по указанным измерениям.
    print("\n46. torch.tile(input, dims)")
    small_tensor = torch.tensor([[1, 2], [3, 4]])
    tiled = torch.tile(small_tensor, (2, 3))  # повторить 2 раза по строкам, 3 по столбцам
    print(f"   tile (повторить 2x3):\n{tiled}")
    # Исходный тензор
    tensor = torch.tensor([[1, 2],
                           [3, 4]])

    # Повторить 2 раза по строкам, 3 раза по столбцам
    tiled = torch.tile(tensor, (2, 3))
    # [[1, 2, 1, 2, 1, 2],
    #  [3, 4, 3, 4, 3, 4],
    #  [1, 2, 1, 2, 1, 2],  # вторая копия по строкам
    #  [3, 4, 3, 4, 3, 4]]

    # 47. torch.unravel_index() - преобразование плоских индексов в координаты
    print("\n47. torch.unravel_index(indices, shape)")
    flat_indices = torch.tensor([0, 4, 8, 11])
    shape = torch.Size([3, 4])  # как base_tensor
    coordinates = torch.unravel_index(flat_indices, shape)
    print(f"   flat индексы {flat_indices} в форме {shape}: {coordinates}")
    # Плоские индексы (как если бы тензор был выровнен в 1D)
    flat_indices = torch.tensor([0, 4, 8, 11])

    # Форма исходного тензора
    shape = torch.Size([3, 4])  # матрица 3x4

    # Преобразование в координаты (строка, столбец)
    coordinates = torch.unravel_index(flat_indices, shape)
    # (tensor([0, 1, 2, 2]), tensor([0, 0, 0, 3]))
    # Это означает:
    # 0 → (0, 0)   # первая строка, первый столбец
    # 4 → (1, 0)   # вторая строка, первый столбец
    # 8 → (2, 0)   # третья строка, первый столбец
    # 11 → (2, 3)  # третья строка, четвертый столбец
    print(f"   flat индексы {flat_indices} в форме {shape}: {coordinates}")

    # 48. torch.where() - условный выбор
    print("\n48. torch.where(condition, x, y)")
    condition = base_tensor > 5
    x = torch.ones_like(base_tensor) * 100
    y = torch.zeros_like(base_tensor)
    where_result = torch.where(condition, x, y)
    print(f"   where (элементы >5 заменяем на 100):\n{where_result}")

    # 49. torch.moveaxis() - алиас для movedim
    print("\n49. torch.moveaxis() - алиас torch.movedim()")
    # То же самое что movedim — перемещение измерения в новую позицию.
    # movedim — PyTorch-специфичное имя
    # moveaxis — совместимость с NumPy (np.moveaxis)

    # 50. torch.conj() - сопряженный вид (комплексное сопряжение)
    print("\n50. torch.conj(input)")
    complex_num = torch.complex(torch.tensor([1.0]), torch.tensor([2.0]))
    conjugated = torch.conj(complex_num)
    print(f"   {complex_num} -> conj -> {conjugated}")

    # 51. torch.diagonal() - получение диагонали
    print("\n51. torch.diagonal(input, offset=0, dim1=0, dim2=1)")
    diag = torch.diagonal(base_tensor)
    print(f"   диагональ матрицы: {diag}")


def demonstrate_random_sampling():
    print("\n" + "=" * 70)
    print("СЛУЧАЙНЫЕ ВЫБОРКИ (RANDOM SAMPLING)")
    print("=" * 70)

    # Устанавливаем seed для воспроизводимости
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    # 1. torch.seed() - установка seed для CPU
    print("1. torch.seed()")
    original_seed = torch.seed()
    print(f"   Установлен seed: {original_seed}")

    # 2. torch.manual_seed() - ручная установка seed
    print("\n2. torch.manual_seed(seed)")
    torch.manual_seed(123)
    random1 = torch.randn(3)
    print(f"   После seed(123): {random1}")

    torch.manual_seed(123)
    random2 = torch.randn(3)
    print(f"   Снова seed(123): {random2}")
    print(f"   Совпадают: {torch.allclose(random1, random2)}")

    # 3. torch.initial_seed() - получение текущего seed
    print("\n3. torch.initial_seed()")
    current_seed = torch.initial_seed()
    print(f"   Текущий seed: {current_seed}")

    # 4. torch.get_rng_state() - получение состояния генератора
    print("\n4. torch.get_rng_state()")
    rng_state = torch.get_rng_state()
    print(f"   Состояние генератора: shape = {rng_state.shape}, dtype = {rng_state.dtype}")

    # 5. torch.set_rng_state() - установка состояния генератора
    print("\n5. torch.set_rng_state(new_state)")
    # Сохраняем состояние
    saved_state = torch.get_rng_state()

    # Генерируем случайные числа
    numbers1 = torch.randn(5)

    print("БАЗОВЫЕ РАСПРЕДЕЛЕНИЯ:")
    print("-" * 40)
    # Распределений очень много под каждую задачу, тут приведены все те которые реализованы в PyTorch

    # 1. torch.bernoulli() - распределение Бернулли
    print("\n1. torch.bernoulli(input, *, generator=None, out=None)")
    probs = torch.tensor([0.3, 0.5, 0.7, 0.9])
    bernoulli_samples = torch.bernoulli(probs)
    print(f"   Вероятности: {probs}")
    print(f"   Бернулли (0/1): {bernoulli_samples}")

    # 2. torch.multinomial() - мультиномиальное распределение
    print("\n2. torch.multinomial(input, num_samples, replacement=False, *, generator=None, out=None)")
    weights = torch.tensor([0.1, 0.2, 0.3, 0.4])
    multinomial_samples = torch.multinomial(weights, num_samples=10, replacement=True)
    print(f"   Веса: {weights}")
    print(f"   Мультиномиальная выборка (10 samples): {multinomial_samples}")

    # 3. torch.normal() - нормальное распределение
    print("\n3. torch.normal(mean, std, *, generator=None, out=None)")
    # Вариант 1: mean и std как тензоры одинаковой формы
    means = torch.tensor([1.0, 2.0, 3.0])
    stds = torch.tensor([0.1, 0.2, 0.3])
    normal_samples1 = torch.normal(means, stds)
    print(f"   normal(mean={means}, std={stds}):")
    print(f"   {normal_samples1}")

    # Вариант 2: mean как тензор, std как число
    normal_samples2 = torch.normal(means, 0.5)
    print(f"\n   normal(mean={means}, std=0.5):")
    print(f"   {normal_samples2}")

    # 4. torch.poisson() - распределение Пуассона
    print("\n4. torch.poisson(input, generator=None)")
    rates = torch.tensor([1.0, 2.0, 5.0, 10.0])
    poisson_samples = torch.poisson(rates)
    print(f"   Параметры Пуассона (λ): {rates}")
    print(f"   Пуассоновские выборки: {poisson_samples}")

    print("\nРАВНОМЕРНОЕ РАСПРЕДЕЛЕНИЕ:")
    print("-" * 40)

    # 5. torch.rand() - равномерное распределение [0, 1)
    print("\n5. torch.rand(*size, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False)")
    uniform_matrix = torch.rand(2, 3)
    print(f"   rand(2, 3) [0, 1):\n{uniform_matrix}")

    # 6. torch.rand_like() - равномерное, как другой тензор
    print(
        "\n6. torch.rand_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=torch.preserve_format)")
    template = torch.zeros(3, 2)
    uniform_like = torch.rand_like(template)
    print(f"   rand_like(zeros(3, 2)):\n{uniform_like}")

    # 7. torch.randint() - случайные целые числа
    print(
        "\n7. torch.randint(low=0, high, size, *, generator=None, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False)")
    int_samples = torch.randint(10, 20, (3, 4))  # от 10 (включительно) до 20 (исключительно)
    print(f"   randint(10, 20, (3, 4)):\n{int_samples}")

    # 8. torch.randint_like() - целые, как другой тензор
    print(
        "\n8. torch.randint_like(input, low=0, high, *, dtype=None, layout=torch.strided, device=None, requires_grad=False, memory_format=torch.preserve_format)")
    int_like = torch.randint_like(template, 0, 100)
    print(f"   randint_like(zeros(3, 2), 0, 100):\n{int_like}")

    print("\nНОРМАЛЬНОЕ РАСПРЕДЕЛЕНИЕ (STANDARD):")
    print("-" * 40)

    # 9. torch.randn() - стандартное нормальное распределение N(0, 1)
    print("\n9. torch.randn(*size, *, out=None, dtype=None, layout=torch.strided, device=None, requires_grad=False)")
    normal_matrix = torch.randn(2, 3)
    print(f"   randn(2, 3) N(0,1):\n{normal_matrix}")
    print(f"   Среднее: {normal_matrix.mean():.3f}, Стандартное отклонение: {normal_matrix.std():.3f}")

    # 10. torch.randn_like() - стандартное нормальное, как другой тензор
    print(
        "\n10. torch.randn_like(input, *, dtype=None, layout=None, device=None, requires_grad=False, memory_format=torch.preserve_format)")
    normal_like = torch.randn_like(template)
    print(f"   randn_like(zeros(3, 2)):\n{normal_like}")

    print("\nСПЕЦИАЛЬНЫЕ МЕТОДЫ:")
    print("-" * 40)

    # 11. torch.randperm() - случайная перестановка
    print(
        "\n11. torch.randperm(n, *, generator=None, out=None, dtype=torch.int64, layout=torch.strided, device=None, requires_grad=False, pin_memory=False)")
    permutation = torch.randperm(10)
    print(f"   randperm(10): {permutation}")

    # 12. torch.manual_seed() - установка seed
    print("\n12. torch.manual_seed(seed)")
    torch.manual_seed(123)
    sample1 = torch.randn(3)
    torch.manual_seed(123)
    sample2 = torch.randn(3)
    print(f"   seed(123): {sample1}")
    print(f"   снова seed(123): {sample2}")
    print(f"   Воспроизводимость: {torch.allclose(sample1, sample2)}")

    # 13. torch.seed() - random seed
    print("\n13. torch.seed()")
    seed_value = torch.seed()
    print(f"   Установлен seed: {seed_value}")

    # 14. torch.initial_seed() - текущий seed
    print("\n14. torch.initial_seed()")
    current_seed = torch.initial_seed()
    print(f"   Текущий seed: {current_seed}")

    # 15. torch.get_rng_state() / torch.set_rng_state()
    print("\n15. torch.get_rng_state() / torch.set_rng_state()")
    state = torch.get_rng_state()
    print(f"   Состояние генератора сохранено (size: {state.shape})")

    # Восстанавливаем состояние
    torch.set_rng_state(saved_state)
    numbers2 = torch.randn(5)

    print(f"   После восстановления состояния:")
    print(f"   numbers1: {numbers1}")
    print(f"   numbers2: {numbers2}")
    print(f"   Совпадают: {torch.allclose(numbers1, numbers2)}")

    # Восстанавливаем исходный seed
    torch.manual_seed(42)


def demonstrate_pointwise_ops_complete():
    print("\n" + "=" * 70)
    print("ПОЛНЫЙ БЛОК ПОЭЛЕМЕНТНЫХ ОПЕРАЦИЙ (POINTWISE OPS)")
    print("=" * 70)

    # Создаем тестовые тензоры
    a = torch.tensor([1.0, 2.0, 3.0, 4.0])
    b = torch.tensor([2.0, 2.0, 2.0, 2.0])
    c = torch.tensor([-1.0, 0.0, 1.0, 2.0])
    int_a = torch.tensor([5, 6, 7, 8])
    int_b = torch.tensor([2, 3, 4, 5])

    print("АБСОЛЮТНЫЕ ЗНАЧЕНИЯ И РАСПОЛОЖЕНИЕ:")
    print("-" * 40)

    # 1. torch.abs() / torch.absolute()
    print("\n1. torch.abs() / torch.absolute()")
    abs_result = torch.abs(c)
    absolute_result = torch.absolute(c)
    print(f"   abs({c}) = {abs_result}")
    print(f"   absolute({c}) = {absolute_result}")

    # 2. torch.positive() - возвращает входной тензор
    print("\n2. torch.positive()")
    pos_result = torch.positive(a)
    print(f"   positive({a}) = {pos_result}")

    # 3. torch.neg() / torch.negative()
    print("\n3. torch.neg() / torch.negative()")
    neg_result = torch.neg(a)
    negative_result = torch.negative(a)
    print(f"   neg({a}) = {neg_result}")
    print(f"   negative({a}) = {negative_result}")

    print("\nТРИГОНОМЕТРИЧЕСКИЕ ФУНКЦИИ:")
    print("-" * 40)

    angles = torch.tensor([0.0, torch.pi / 6, torch.pi / 4, torch.pi / 2])

    # 4. Тригонометрические функции и их алиасы
    print("\n4. sin/cos/tan и обратные")
    sin_result = torch.sin(angles)
    cos_result = torch.cos(angles)
    tan_result = torch.tan(angles)
    print(f"   sin({angles}) = {sin_result}")
    print(f"   cos({angles}) = {cos_result}")

    # 5. Обратные тригонометрические
    small = torch.tensor([0.0, 0.5, 0.707])
    print("\n5. Обратные тригонометрические:")
    asin_result = torch.asin(small)  # arcsin алиас
    acos_result = torch.acos(small)  # arccos алиас
    atan_result = torch.atan(small)  # arctan алиас
    print(f"   asin({small}) = {asin_result}")

    # 6. atan2 / arctan2
    print("\n6. torch.atan2() / torch.arctan2()")
    y = torch.tensor([1.0, 1.0, -1.0, -1.0])
    x = torch.tensor([1.0, -1.0, -1.0, 1.0])
    atan2_result = torch.atan2(y, x)  # угол точки (x,y)
    print(f"   atan2(y={y}, x={x}) = {atan2_result}")

    print("\nГИПЕРБОЛИЧЕСКИЕ ФУНКЦИИ:")
    print("-" * 40)

    # 7. Гиперболические функции
    print("\n7. sinh/cosh/tanh и обратные")
    sinh_result = torch.sinh(a)
    cosh_result = torch.cosh(a)
    tanh_result = torch.tanh(a)
    print(f"   sinh({a}) = {sinh_result}")
    print(f"   cosh({a}) = {cosh_result}")

    # 8. Обратные гиперболические
    print("\n8. Обратные гиперболические:")
    asinh_result = torch.asinh(a)  # arcsinh алиас
    acosh_result = torch.acosh(a + 1)  # нужно a>1
    atanh_result = torch.atanh(torch.tensor([0.0, 0.5, 0.8]))
    print(f"   asinh({a}) = {asinh_result}")

    print("\nЭКСПОНЕНЦИАЛЬНЫЕ И ЛОГАРИФМИЧЕСКИЕ:")
    print("-" * 40)

    # 9. Экспоненциальные функции
    print("\n9. Экспоненты:")
    exp_result = torch.exp(a)
    exp2_result = torch.special.exp2(a) if hasattr(torch.special, 'exp2') else None
    expm1_result = torch.special.expm1(a) if hasattr(torch.special, 'expm1') else None
    print(f"   exp({a}) = {exp_result}")
    if exp2_result is not None:
        print(f"   exp2({a}) = {exp2_result}")

    # 10. Логарифмические функции
    print("\n10. Логарифмы:")
    log_result = torch.log(a)
    log2_result = torch.log2(a)
    log10_result = torch.log10(a)
    log1p_result = torch.log1p(a)  # log(1+x)
    print(f"   log({a}) = {log_result}")
    print(f"   log2({a}) = {log2_result}")
    print(f"   log10({a}) = {log10_result}")

    # 11. logaddexp и logaddexp2
    print("\n11. logaddexp / logaddexp2")
    logaddexp_result = torch.logaddexp(torch.tensor([1.0]), torch.tensor([2.0]))
    logaddexp2_result = torch.logaddexp2(torch.tensor([1.0]), torch.tensor([2.0]))
    print(f"   logaddexp(1, 2) = {logaddexp_result}")
    print(f"   logaddexp2(1, 2) = {logaddexp2_result}")

    print("\nСТЕПЕННЫЕ И КОРНИ:")
    print("-" * 40)

    # 12. Степени и корни
    print("\n12. pow / sqrt / rsqrt")
    pow_result = torch.pow(a, 2)
    sqrt_result = torch.sqrt(a)
    rsqrt_result = torch.rsqrt(a)  # 1/sqrt(x)
    print(f"   pow({a}, 2) = {pow_result}")
    print(f"   sqrt({a}) = {sqrt_result}")
    print(f"   rsqrt({a}) = {rsqrt_result}")

    # 13. float_power
    print("\n13. torch.float_power()")
    float_power_result = torch.float_power(a, 2.5)
    print(f"   float_power({a}, 2.5) = {float_power_result}")

    # 14. reciprocal
    print("\n14. torch.reciprocal()")
    reciprocal_result = torch.reciprocal(a)
    print(f"   reciprocal({a}) = {reciprocal_result}")

    print("\nОКРУГЛЕНИЕ И УСЕЧЕНИЕ:")
    print("-" * 40)

    floats = torch.tensor([1.4, 1.5, 1.6, -1.4, -1.5, -1.6])

    # 15. Округление
    print("\n15. Округление:")
    round_result = torch.round(floats)
    floor_result = torch.floor(floats)
    ceil_result = torch.ceil(floats)
    trunc_result = torch.trunc(floats)  # fix алиас
    print(f"   round({floats}) = {round_result}")
    print(f"   floor({floats}) = {floor_result}")
    print(f"   ceil({floats}) = {ceil_result}")

    # 16. frac - дробная часть
    print("\n16. torch.frac()")
    frac_result = torch.frac(floats)
    print(f"   frac({floats}) = {frac_result}")

    # 17. clamp / clip - ограничивает значения тензора в заданном диапазоне.
    print("\n17. torch.clamp() / torch.clip()")
    clamp_result = torch.clamp(a, min=2.0, max=3.5)
    clip_result = torch.clip(a, min=2.0, max=3.5)
    print(f"   clamp({a}, 2.0, 3.5) = {clamp_result}")
    print(f"   clip({a}, 2.0, 3.5) = {clip_result}")

    print("\nБИТОВЫЕ ОПЕРАЦИИ:")
    print("-" * 40)

    bit_a = torch.tensor([0b1010, 0b1100], dtype=torch.int32)
    bit_b = torch.tensor([0b0110, 0b0011], dtype=torch.int32)

    # 18. Битовая арифметика
    print("\n18. Битовая арифметика:")
    bit_a = torch.tensor([5], dtype=torch.int32)  # 0101 в двоичной
    bit_b = torch.tensor([3], dtype=torch.int32)  # 0011 в двоичной

    bitwise_not = torch.bitwise_not(bit_a)
    bitwise_and = torch.bitwise_and(bit_a, bit_b)
    bitwise_or = torch.bitwise_or(bit_a, bit_b)
    bitwise_xor = torch.bitwise_xor(bit_a, bit_b)

    # Используем .item() для получения скалярного значения
    print(f"   bitwise_not({bit_a.item():b}) = {bitwise_not.item():b}")
    print(f"   bitwise_and({bit_a.item():b}, {bit_b.item():b}) = {bitwise_and.item():b}")
    print(f"   bitwise_or({bit_a.item():b}, {bit_b.item():b}) = {bitwise_or.item():b}")
    print(f"   bitwise_xor({bit_a.item():b}, {bit_b.item():b}) = {bitwise_xor.item():b}")

    # 19. Битовые сдвиги
    print("\n19. Битовые сдвиги:")
    shift_left = torch.bitwise_left_shift(bit_a, 1)  # 0101 << 1 = 1010 (10 в десятичной)
    shift_right = torch.bitwise_right_shift(bit_a, 1)  # 0101 >> 1 = 0010 (2 в десятичной)
    print(f"   {bit_a.item():b} << 1 = {shift_left.item():b}")
    print(f"   {bit_a.item():b} >> 1 = {shift_right.item():b}")

    print("\nКОМПЛЕКСНЫЕ ЧИСЛА:")
    print("-" * 40)

    # 20. Комплексные операции
    complex_tensor = torch.complex(
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([4.0, 5.0, 6.0])
    )

    print("\n20. Комплексные операции:")
    angle_result = torch.angle(complex_tensor)  # фаза
    real_result = torch.real(complex_tensor)  # действительная часть
    imag_result = torch.imag(complex_tensor)  # мнимая часть
    conj_result = torch.conj_physical(complex_tensor)  # физическое сопряжение
    print(f"   angle({complex_tensor}) = {angle_result}")
    print(f"   real({complex_tensor}) = {real_result}")
    print(f"   imag({complex_tensor}) = {imag_result}")

    # 21. sgn для комплексных чисел
    print("\n21. torch.sgn() для комплексных")
    sgn_result = torch.sgn(complex_tensor) if hasattr(torch, 'sgn') else None
    if sgn_result is not None:
        print(f"   sgn({complex_tensor}) = {sgn_result}")

    print("\nСПЕЦИАЛЬНЫЕ МАТЕМАТИЧЕСКИЕ ФУНКЦИИ:")
    print("-" * 40)

    # 22. Специальные функции
    print("\n22. Специальные функции (если доступны):")
    if hasattr(torch.special, 'erf'):
        erf_result = torch.special.erf(a)
        erfc_result = torch.special.erfc(a)
        print(f"   erf({a}) = {erf_result}")
        print(f"   erfc({a}) = {erfc_result}")

    # 23. Гамма-функции
    if hasattr(torch.special, 'gammainc'):
        gamma_input = torch.tensor([0.5, 1.0, 1.5])
        igamma_result = torch.special.gammainc(gamma_input, torch.tensor([1.0]))
        igammac_result = torch.special.gammaincc(gamma_input, torch.tensor([1.0]))
        print(f"   igamma({gamma_input}, 1) = {igamma_result}")
        print(f"   igammac({gamma_input}, 1) = {igammac_result}")

    # 24. sigmoid / expit
    print("\n24. sigmoid / expit")
    if hasattr(torch.special, 'expit'):
        sigmoid_result = torch.special.expit(a)
        print(f"   sigmoid({a}) = {sigmoid_result}")

    print("\nУГЛЫ И ПРЕОБРАЗОВАНИЯ:")
    print("-" * 40)

    # 25. Преобразование углов
    print("\n25. Преобразование углов:")
    degrees = torch.tensor([0.0, 90.0, 180.0, 270.0])
    radians = torch.tensor([0.0, torch.pi / 2, torch.pi, 3 * torch.pi / 2])

    deg2rad_result = torch.deg2rad(degrees)
    rad2deg_result = torch.rad2deg(radians)
    print(f"   deg2rad({degrees}°) = {deg2rad_result}")
    print(f"   rad2deg({radians}) = {rad2deg_result}")

    print("\nОПЕРАЦИИ ДЕЛЕНИЯ:")
    print("-" * 40)

    # 26. Разные операции деления
    print("\n26. Операции деления:")
    div_result = torch.div(a, b)  # true_divide алиас
    floor_div_result = torch.floor_divide(int_a, int_b)
    fmod_result = torch.fmod(int_a, int_b)  # остаток в стиле C
    remainder_result = torch.remainder(int_a, int_b)  # остаток в стиле Python
    print(f"   {a} / {b} = {div_result}")
    print(f"   {int_a} // {int_b} = {floor_div_result}")
    print(f"   fmod({int_a}, {int_b}) = {fmod_result}")
    print(f"   remainder({int_a}, {int_b}) = {remainder_result}")

    print("\nПРОЧИЕ СПЕЦИАЛЬНЫЕ ОПЕРАЦИИ:")
    print("-" * 40)

    # 27. addcdiv и addcmul
    # addcdiv и addcmul — это оптимизированные математические примитивы для формул вида:
    # a + k × (b / c) ← addcdiv(a, b, c, value=k)
    # a + k × (b × c) ← addcmul(a, b, c, value=k)
    print("\n27. addcdiv / addcmul")
    input_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0])
    tensor1 = torch.tensor([2.0, 3.0, 4.0, 5.0])
    tensor2 = torch.tensor([0.5, 1.0, 1.5, 2.0])

    addcdiv_result = torch.addcdiv(input_tensor, tensor1, tensor2, value=2.0)
    addcmul_result = torch.addcmul(input_tensor, tensor1, tensor2, value=2.0)
    print(f"   addcdiv(input, t1/t2*2) = {addcdiv_result}")
    print(f"   addcmul(input, t1*t2*2) = {addcmul_result}")

    # 28. copysign
    print("\n28. torch.copysign()")
    copysign_result = torch.copysign(a, c)  # величина a, знак c
    print(f"   copysign({a}, {c}) = {copysign_result}")

    # 29. nextafter  копирует знак от одного тензора к величине другого.
    # Берёт абсолютное значение из input и знак из other.
    # Формула: output = abs(input) × sign(other)
    print("\n29. torch.nextafter()")
    nextafter_result = torch.nextafter(torch.tensor([1.0, 2.0]), torch.tensor([1.1, 2.1]))
    print(f"   nextafter([1,2], [1.1,2.1]) = {nextafter_result}")

    # 30. ldexp — возвращает следующее представимое число в направлении другого числа.
    # Находит ближайшее представимое число с плавающей точкой после input в направлении other.
    # Простыми словами: "Какое следующее число можно записать в компьютере от input по направлению к other?"
    print("\n30. torch.ldexp()")
    ldexp_result = torch.ldexp(torch.tensor([1.0, 2.0]), torch.tensor([1, 2]))
    print(f"   ldexp([1,2], [1,2]) = {ldexp_result}")  # 1*2¹, 2*2² = [2, 8]

    # 31. lerp — линейная интерполяция (Linear intERPolation) между двумя тензорами.
    # Вычисляет точку на прямой между start и end по формуле:
    # output = start + weight × (end - start)
    # где weight ∈ [0, 1]:
    print("\n31. torch.lerp()")
    start = torch.tensor([1.0, 2.0, 3.0])
    end = torch.tensor([10.0, 20.0, 30.0])
    lerp_result = torch.lerp(start, end, 0.5)  # линейная интерполяция
    print(f"   lerp({start}, {end}, 0.5) = {lerp_result}")

    # 32. signbit — проверяет знаковый бит числа.
    # Возвращает True если число отрицательное, False если положительное или ноль.
    # Но с нюансами: работает на уровне битового представления чисел!
    print("\n32. torch.signbit()")
    signbit_result = torch.signbit(c)
    print(f"   signbit({c}) = {signbit_result}")

    # 33. hypot
    print("\n33. torch.hypot()")
    hypot_result = torch.hypot(torch.tensor([3.0]), torch.tensor([4.0]))
    print(f"   hypot(3, 4) = {hypot_result}")  # √(3²+4²) = 5

    # 34. xlogy
    # Вычисляет a * log(b), но более безопасно, чем прямое перемножение
    # xlogy(a, b) = a * log(b)
    print("\n34. torch.xlogy()")
    if hasattr(torch, 'xlogy'):
        xlogy_result = torch.xlogy(a, b)
        print(f"   xlogy({a}, {b}) = {xlogy_result}")  # a * log(b)

    # 35. nan_to_num - очистка данных от некорректных значений перед вычислениями
    # Создается тензор с "особенными" значениями:
    # 1.0 - обычное число
    # float('nan') - Not a Number (не число)
    # float('inf') - положительная бесконечность
    # -float('inf') - отрицательная бесконечность
    # nan_to_num() заменяет эти специальные значения:

    # nan=0.0 - все NaN заменяются на 0.0
    # posinf=100.0 - положительная бесконечность заменяется на 100.0
    # neginf=-100.0 - отрицательная бесконечность заменяется на -100.0
    print("\n35. torch.nan_to_num()")
    nan_tensor = torch.tensor([1.0, float('nan'), float('inf'), -float('inf')])
    nan_to_num_result = torch.nan_to_num(nan_tensor, nan=0.0, posinf=100.0, neginf=-100.0)
    print(f"   nan_to_num({nan_tensor}) = {nan_to_num_result}")

    # Восстанавливаем seed
    torch.manual_seed(42)

def demonstrate_reduction_ops_complete():
    print("\n" + "=" * 70)
    print("REDUCTION OPERATIONS")
    print("=" * 70)

    tensor = torch.tensor([
        [1, 5, 3],
        [4, 2, 6],
        [7, 0, 8]
    ], dtype=torch.float32)

    # 1. argmax - индекс максимального значения
    print("1. torch.argmax()")
    print(f"   argmax всего тензора: {torch.argmax(tensor)}")  # 8-й элемент (индекс 8)
    print(f"   argmax по строкам (dim=0): {torch.argmax(tensor, dim=0)}")
    print(f"   argmax по столбцам (dim=1): {torch.argmax(tensor, dim=1)}")
    # argmax по столбцам: [1] (индекс 5), [2] (индекс 6), [2] (индекс 8)

    # 2. argmin - индекс минимального значения
    print("\n2. torch.argmin()")
    print(f"   argmin всего тензора: {torch.argmin(tensor)}")  # 0-й элемент (индекс 7)
    print(f"   argmin по строкам (dim=0): {torch.argmin(tensor, dim=0)}")
    print(f"   argmin по столбцам (dim=1): {torch.argmin(tensor, dim=1)}")

    # 3. amax - максимальное значение (аналог max но возвращает только значение)
    print("\n3. torch.amax()")
    print(f"   amax всего тензора: {torch.amax(tensor)}")  # 8
    print(f"   amax по строкам (dim=0): {torch.amax(tensor, dim=0)}")
    print(f"   amax по столбцам (dim=1): {torch.amax(tensor, dim=1)}")

    # 4. amin - минимальное значение
    print("\n4. torch.amin()")
    print(f"   amin всего тензора: {torch.amin(tensor)}")  # 0
    print(f"   amin по строкам (dim=0): {torch.amin(tensor, dim=0)}")
    print(f"   amin по столбцам (dim=1): {torch.amin(tensor, dim=1)}")

    # 5. aminmax - сразу минимум и максимум
    print("\n5. torch.aminmax()")
    min_val, max_val = torch.aminmax(tensor)
    print(f"   aminmax всего тензора: min={min_val}, max={max_val}")

    # 6. all - проверяет, все ли элементы True
    print("\n6. torch.all()")
    bool_tensor = torch.tensor([True, True, False])
    print(f"   all([True, True, False]): {torch.all(bool_tensor)}")
    print(f"   all(tensor > 0): {torch.all(tensor > 0)}")  # все ли > 0?

    # 7. any - проверяет, есть ли хоть один True
    print("\n7. torch.any()")
    print(f"   any([True, True, False]): {torch.any(bool_tensor)}")
    print(f"   any(tensor > 5): {torch.any(tensor > 5)}")  # есть ли > 5?

    # 8. max - максимальное значение (может вернуть и индексы)
    print("\n8. torch.max()")
    print(f"   max всего тензора: {torch.max(tensor)}")
    values, indices = torch.max(tensor, dim=1)
    print(f"   max по столбцам: values={values}, indices={indices}")

    # 9. min - минимальное значение
    print("\n9. torch.min()")
    print(f"   min всего тензора: {torch.min(tensor)}")
    values, indices = torch.min(tensor, dim=1)
    print(f"   min по столбцам: values={values}, indices={indices}")

    # 10. dist - расстояние между тензорами
    print("\n10. torch.dist()")
    tensor2 = torch.tensor([[0, 2, 1], [1, 3, 4], [2, 1, 3]], dtype=torch.float32)
    print(f"   L1-норма (p=1): {torch.dist(tensor, tensor2, p=1)}")
    print(f"   L2-норма (p=2): {torch.dist(tensor, tensor2, p=2)}")
    print(f"   Бесконечная норма (p=inf): {torch.dist(tensor, tensor2, p=float('inf'))}")

    # 11. logsumexp - логарифм суммы экспонент (стабильная версия log(sum(exp(x))))
    print("\n11. torch.logsumexp()")

    # ВСЕГДА указываем dim!
    print(f"   logsumexp по строкам (dim=0): {torch.logsumexp(tensor, dim=0)}")
    print(f"   logsumexp по столбцам (dim=1): {torch.logsumexp(tensor, dim=1)}")
    print(f"   logsumexp по всему тензору (dim=(0, 1)): {torch.logsumexp(tensor, dim=(0, 1))}")

    # Дополнительно можно показать разницу с обычным вычислением:
    print(f"\n   Проверка на маленьких числах:")
    small_tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    print(f"   Тензор:\n{small_tensor}")
    print(f"   Прямое вычисление log(sum(exp)): {torch.log(torch.sum(torch.exp(small_tensor)))}")
    print(f"   logsumexp: {torch.logsumexp(small_tensor, dim=(0, 1))}")
    print(
        f"   Результаты совпадают? {torch.allclose(torch.logsumexp(small_tensor, dim=(0, 1)), torch.log(torch.sum(torch.exp(small_tensor))))}")

    # 12. mean - среднее значение
    print("\n12. torch.mean()")
    print(f"   mean всего тензора: {torch.mean(tensor)}")
    print(f"   mean по столбцам: {torch.mean(tensor, dim=1)}")

    # 13. nanmean - среднее, игнорируя NaN
    print("\n13. torch.nanmean()")
    tensor_with_nan = torch.tensor([[1, 2, 3], [4, float('nan'), 6], [7, 8, 9]])
    print(f"   tensor с NaN:\n{tensor_with_nan}")
    print(f"   mean (обычный): {torch.mean(tensor_with_nan)}")
    print(f"   nanmean: {torch.nanmean(tensor_with_nan)}")

    # 14. median - медиана
    print("\n14. torch.median()")
    print(f"   median всего тензора: {torch.median(tensor)}")
    values, indices = torch.median(tensor, dim=1)
    print(f"   median по столбцам: values={values}, indices={indices}")

    # 15. nanmedian - медиана, игнорируя NaN
    print("\n15. torch.nanmedian()")
    print(f"   median с NaN (обычный): {torch.median(tensor_with_nan)}")
    print(f"   nanmedian: {torch.nanmedian(tensor_with_nan)}")

    # 16. mode - мода (самое частое значение)
    print("\n16. torch.mode()")
    tensor_for_mode = torch.tensor([[1, 2, 2, 3], [4, 4, 4, 5], [6, 7, 7, 7]])
    print(f"   tensor для mode:\n{tensor_for_mode}")
    values, indices = torch.mode(tensor_for_mode, dim=1)
    print(f"   mode по строкам: values={values}, indices={indices}")

    # 17. norm - норма тензора
    print("\n17. torch.norm()")
    print(f"   Frobenius norm (по умолчанию): {torch.norm(tensor)}")
    print(f"   L1 norm: {torch.norm(tensor, p=1)}")
    print(f"   L2 norm: {torch.norm(tensor, p=2)}")
    print(f"   Норма по строкам: {torch.norm(tensor, dim=1, p=2)}")

    # 18. nansum - сумма, игнорируя NaN
    print("\n18. torch.nansum()")
    print(f"   sum с NaN (обычный): {torch.sum(tensor_with_nan)}")
    print(f"   nansum: {torch.nansum(tensor_with_nan)}")

    # 19. prod - произведение всех элементов
    print("\n19. torch.prod()")
    print(f"   prod всего тензора: {torch.prod(tensor)}")  # 1*5*3*4*2*6*7*0*8 = 0
    print(f"   prod по строкам: {torch.prod(tensor, dim=0)}")
    print(f"   prod по столбцам: {torch.prod(tensor, dim=1)}")

    # 20. quantile - квантили
    print("\n20. torch.quantile()")
    q_tensor = torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0])
    print(f"   tensor для quantile: {q_tensor}")
    print(f"   0.25 quantile (25%): {torch.quantile(q_tensor, 0.25)}")
    print(f"   0.5 quantile (медиана): {torch.quantile(q_tensor, 0.5)}")
    print(f"   0.75 quantile (75%): {torch.quantile(q_tensor, 0.75)}")

    # 21. nanquantile - квантили, игнорируя NaN
    print("\n21. torch.nanquantile()")
    q_tensor_nan = torch.tensor([1.0, 2.0, float('nan'), 4.0, 5.0])
    print(f"   nanquantile 0.5: {torch.nanquantile(q_tensor_nan, 0.5)}")

    # 22. std - стандартное отклонение
    print("\n22. torch.std()")
    print(f"   std всего тензора: {torch.std(tensor)}")
    print(f"   std по столбцам: {torch.std(tensor, dim=1)}")

    # 23. std_mean - сразу std и mean
    print("\n23. torch.std_mean()")
    std_val, mean_val = torch.std_mean(tensor)
    print(f"   std_mean всего тензора: std={std_val}, mean={mean_val}")

    # 24. sum - сумма
    print("\n24. torch.sum()")
    print(f"   sum всего тензора: {torch.sum(tensor)}")
    print(f"   sum по строкам: {torch.sum(tensor, dim=0)}")
    print(f"   sum по столбцам: {torch.sum(tensor, dim=1)}")

    # 25. unique - уникальные элементы
    print("\n25. torch.unique()")
    tensor_for_unique = torch.tensor([1, 2, 3, 1, 2, 4, 5, 3])
    unique_elements, inverse_indices, counts = torch.unique(
        tensor_for_unique,
        return_inverse=True,
        return_counts=True
    )
    print(f"   Исходный: {tensor_for_unique}")
    print(f"   Уникальные: {unique_elements}")
    print(f"   Inverse indices: {inverse_indices}")  # Индексы для восстановления
    print(f"   Counts: {counts}")  # Количество каждого элемента

    # 26. unique_consecutive - уникальные последовательные элементы
    print("\n26. torch.unique_consecutive()")
    consecutive_tensor = torch.tensor([1, 1, 2, 2, 2, 3, 1, 1, 2])
    unique_consecutive = torch.unique_consecutive(consecutive_tensor)
    print(f"   Исходный: {consecutive_tensor}")
    print(f"   Unique consecutive: {unique_consecutive}")

    # 27. var - дисперсия
    print("\n27. torch.var()")
    print(f"   var всего тензора: {torch.var(tensor)}")
    print(f"   var по столбцам: {torch.var(tensor, dim=1)}")

    # 28. var_mean - сразу var и mean
    print("\n28. torch.var_mean()")
    var_val, mean_val = torch.var_mean(tensor)
    print(f"   var_mean всего тензора: var={var_val}, mean={mean_val}")

    # 29. count_nonzero - подсчет ненулевых элементов
    print("\n29. torch.count_nonzero()")
    print(f"   count_nonzero всего тензора: {torch.count_nonzero(tensor)}")
    print(f"   count_nonzero по строкам: {torch.count_nonzero(tensor, dim=0)}")

    # 30. hash_tensor - хэш тензора (экспериментальная функция)
    print("\n30. torch.hash_tensor() (экспериментальная)")
    if hasattr(torch, 'hash_tensor'):
        hash_result = torch.hash_tensor(tensor)
        print(f"   Хэш тензора: {hash_result}")
    else:
        print("   hash_tensor не доступна в этой версии PyTorch")


def demonstrate_comparison_ops_complete():
    print("\n" + "=" * 70)
    print("COMPARISON OPERATIONS")
    print("=" * 70)

    tensor1 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    tensor2 = torch.tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    tensor3 = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # такой же как tensor1

    # 1. allclose - проверяет близость тензоров с допуском
    print("1. torch.allclose()")
    print(f"   allclose(tensor1, tensor2): {torch.allclose(tensor1, tensor2)}")
    print(f"   allclose(tensor1, tensor3): {torch.allclose(tensor1, tensor3)}")
    print(f"   allclose(tensor1, tensor2, rtol=0.5): {torch.allclose(tensor1, tensor2, rtol=0.5)}")
    # rtol - относительный допуск, atol - абсолютный допуск

    # 2. argsort - индексы для сортировки
    print("\n2. torch.argsort()")
    print(f"   argsort tensor2: {torch.argsort(tensor2)}")
    print(f"   argsort по строкам (dim=1): {torch.argsort(tensor2, dim=1)}")
    print(f"   argsort по столбцам (dim=0): {torch.argsort(tensor2, dim=0)}")
    print(f"   argsort descending: {torch.argsort(tensor2, descending=True)}")

    # 3. eq - поэлементное равенство
    print("\n3. torch.eq() (element-wise equality)")
    print(f"   tensor1 == tensor2:\n{torch.eq(tensor1, tensor2)}")
    print(f"   tensor1 == tensor3:\n{torch.eq(tensor1, tensor3)}")
    print(f"   tensor1 == 5.0:\n{torch.eq(tensor1, 5.0)}")

    # 4. equal - полное равенство тензоров
    print("\n4. torch.equal() (full tensor equality)")
    print(f"   equal(tensor1, tensor2): {torch.equal(tensor1, tensor2)}")
    print(f"   equal(tensor1, tensor3): {torch.equal(tensor1, tensor3)}")

    # 5. ge / greater_equal - больше или равно
    print("\n5. torch.ge() / greater_equal")
    print(f"   tensor1 >= tensor2:\n{torch.ge(tensor1, tensor2)}")
    print(f"   tensor1 >= 3.0:\n{torch.ge(tensor1, 3.0)}")

    # 6. gt / greater - строго больше
    print("\n6. torch.gt() / greater")
    print(f"   tensor1 > tensor2:\n{torch.gt(tensor1, tensor2)}")
    print(f"   tensor1 > 3.0:\n{torch.gt(tensor1, 3.0)}")

    # 7. isclose - поэлементная проверка близости
    print("\n7. torch.isclose()")
    close_tensor1 = torch.tensor([1.0, 2.0, 3.000001])
    close_tensor2 = torch.tensor([1.0, 2.0, 3.0])
    print(f"   isclose([1, 2, 3.000001], [1, 2, 3]): {torch.isclose(close_tensor1, close_tensor2)}")
    print(f"   isclose с atol=1e-5: {torch.isclose(close_tensor1, close_tensor2, atol=1e-5)}")

    # 8. isfinite - проверка на конечность
    print("\n8. torch.isfinite()")
    finite_tensor = torch.tensor([1.0, float('inf'), float('-inf'), float('nan'), 5.0])
    print(f"   isfinite([1, inf, -inf, nan, 5]): {torch.isfinite(finite_tensor)}")

    # 9. isin - проверка принадлежности
    print("\n9. torch.isin()")
    elements = torch.tensor([1, 2, 3, 4, 5])
    test_elements = torch.tensor([2, 4, 6])
    print(f"   isin([1,2,3,4,5], [2,4,6]): {torch.isin(elements, test_elements)}")

    # 10. isinf - проверка на бесконечность
    print("\n10. torch.isinf()")
    print(f"   isinf([1, inf, -inf, nan, 5]): {torch.isinf(finite_tensor)}")

    # 11. isposinf - проверка на +бесконечность
    print("\n11. torch.isposinf()")
    print(f"   isposinf([1, inf, -inf, nan, 5]): {torch.isposinf(finite_tensor)}")

    # 12. isneginf - проверка на -бесконечность
    print("\n12. torch.isneginf()")
    print(f"   isneginf([1, inf, -inf, nan, 5]): {torch.isneginf(finite_tensor)}")

    # 13. isnan - проверка на NaN
    # это функция, которая проверяет каждый элемент тензора и возвращает True, если элемент является NaN
    # (Not a Number - "не число"), и False в противном случае.
    print("\n13. torch.isnan()")
    print(f"   isnan([1, inf, -inf, nan, 5]): {torch.isnan(finite_tensor)}")

    # 14. isreal - проверка на вещественное число
    print("\n14. torch.isreal()")
    complex_tensor = torch.complex(
        torch.tensor([1.0, 2.0, 3.0]),
        torch.tensor([0.0, 0.0, 1.0])
    )
    print(f"   isreal([1+0j, 2+0j, 3+1j]): {torch.isreal(complex_tensor)}")

    # 15. kthvalue - k-й наименьший элемент
    print("\n15. torch.kthvalue()")
    tensor_for_kth = torch.tensor([[3, 1, 4], [1, 5, 9], [2, 6, 5]])
    print(f"   Исходный тензор:\n{tensor_for_kth}")
    for k in [1, 2, 3]:
        values, indices = torch.kthvalue(tensor_for_kth, k, dim=1)
        print(f"   {k}-й наименьший по строкам: values={values}, indices={indices}")

    # 16. le / less_equal - меньше или равно
    print("\n16. torch.le() / less_equal")
    print(f"   tensor1 <= tensor2:\n{torch.le(tensor1, tensor2)}")
    print(f"   tensor1 <= 3.0:\n{torch.le(tensor1, 3.0)}")

    # 17. lt / less - строго меньше
    print("\n17. torch.lt() / less")
    print(f"   tensor1 < tensor2:\n{torch.lt(tensor1, tensor2)}")
    print(f"   tensor1 < 3.0:\n{torch.lt(tensor1, 3.0)}")

    # 18. maximum - поэлементный максимум
    print("\n18. torch.maximum()")
    print(f"   maximum(tensor1, tensor2):\n{torch.maximum(tensor1, tensor2)}")

    # 19. minimum - поэлементный минимум
    print("\n19. torch.minimum()")
    print(f"   minimum(tensor1, tensor2):\n{torch.minimum(tensor1, tensor2)}")

    # 20. fmax - поэлементный максимум (особая обработка NaN)
    print("\n20. torch.fmax()")
    tensor_nan1 = torch.tensor([1.0, float('nan'), 3.0])
    tensor_nan2 = torch.tensor([2.0, 2.0, float('nan')])
    print(f"   fmax([1, nan, 3], [2, 2, nan]): {torch.fmax(tensor_nan1, tensor_nan2)}")

    # 21. fmin - поэлементный минимум (особая обработка NaN)
    print("\n21. torch.fmin()")
    print(f"   fmin([1, nan, 3], [2, 2, nan]): {torch.fmin(tensor_nan1, tensor_nan2)}")

    # 22. ne / not_equal - не равно
    print("\n22. torch.ne() / not_equal")
    print(f"   tensor1 != tensor2:\n{torch.ne(tensor1, tensor2)}")
    print(f"   tensor1 != 3.0:\n{torch.ne(tensor1, 3.0)}")

    # 23. sort - сортировка
    print("\n23. torch.sort()")
    tensor_to_sort = torch.tensor([[3, 1, 4], [1, 5, 9], [2, 6, 5]])
    print(f"   Исходный тензор:\n{tensor_to_sort}")
    values, indices = torch.sort(tensor_to_sort, dim=1)
    print(f"   sort по строкам:\nvalues=\n{values}\nindices=\n{indices}")
    values_desc, indices_desc = torch.sort(tensor_to_sort, dim=1, descending=True)
    print(f"   sort descending по строкам:\nvalues=\n{values_desc}")

    # 24. topk - k наибольших элементов
    print("\n24. torch.topk()")
    print(f"   topk(2) по строкам:")
    values, indices = torch.topk(tensor_to_sort, k=2, dim=1)
    print(f"   values:\n{values}\n   indices:\n{indices}")

    print(f"\n   topk(2, largest=False) - k наименьших:")
    values, indices = torch.topk(tensor_to_sort, k=2, dim=1, largest=False)
    print(f"   values:\n{values}\n   indices:\n{indices}")

    # 25. msort - сортировка по первому измерению
    print("\n25. torch.msort()")
    tensor_flat = torch.tensor([3, 1, 4, 1, 5, 9, 2, 6, 5])
    tensor_reshaped = tensor_flat.reshape(3, 3)
    print(f"   Исходный (3x3):\n{tensor_reshaped}")
    print(f"   msort:\n{torch.msort(tensor_reshaped)}")


if __name__ == "__main__":
    demonstrate_all_tensor_methods()
    demonstrate_creation_ops()
    demonstrate_indexing_slicing_ops()
    demonstrate_random_sampling()
    demonstrate_pointwise_ops_complete()
    demonstrate_reduction_ops_complete()
    demonstrate_comparison_ops_complete()