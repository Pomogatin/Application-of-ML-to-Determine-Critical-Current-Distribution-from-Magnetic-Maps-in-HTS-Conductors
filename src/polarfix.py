'''
Экспериментальные данные ВАХ, полученные в результате
экспериментов из-за ошибки, допущенной при первоначальном монтаже
экспериментальной установки имели обратное значение напряжения (рис. 27).
Чтобы исправить эту ошибку и подготовить данные для дальнейшей
обработки была написана программа на языке Python 3, которая выполняет следующие действия:
1. Открывает все текстовые файлы в текущей директории.
2. Читает содержимое каждого файла и сохраняет его в виде списка строк.
3. Ищет строку, которая начинается с "Number\tCurrent, A\tVoltage, mcV\tTime, s", чтобы определить начало секции данных.
4. Для каждой строки в секции данных:
   a. Разделяет строку на части, используя табуляцию в качестве разделителя.
   b. Проверяет, что строка содержит 5 частей (номер    эксперимента, ток, напряжение, время и возможно еще один столбец).
   c. Заменяет запятые на точки в числовых столбцах (ток, напряжение, время).
   d. Меняет знак в столбце напряжения (если напряжение было отрицательным, делает его положительным, и наоборот).
   e. Собирает измененные части обратно в строку и сохраняет ее в новом списке строк.
'''
import glob
for filename in glob.glob("*.txt"):
    print("открываем файл")
    with open(filename, 'r', encoding='utf-8') as file:
        lines = file.readlines()
    new_lines = []
    data_section = False
    for line in lines:
        if not data_section:
            new_lines.append(line)
            if line.strip().startswith("Number\tCurrent, A\tVoltage, mcV\tTime, s"):
                data_section = True
            continue
    parts = line.rstrip('\n').split('\t')
    #print(len(parts))
    if len(parts) == 5:
        # Заменяем запятые на точки во всех числовых столбцах
        for i in [1, 2, 3]:
            parts[i] = parts[i].replace(',', '.')
            #print(parts[3])
        # Меняем знак в столбце Voltage
        voltage = parts[2]
        #print(voltage)
        if voltage.startswith('-'):
            new_voltage = voltage[1:]
            #print(new_voltage)
        else:
            new_voltage = '-' + voltage
            #print(new_voltage)
        parts[2] = new_voltage
        new_line = '\t'.join(parts) + '\n'
        new_lines.append(new_line)
    else:
        new_lines.append(line)
with open(filename, 'w', encoding='utf-8') as file:
    file.writelines(new_lines)