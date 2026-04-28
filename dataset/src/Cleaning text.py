import re

input_file = "handbook_text.txt"
output_file = "handbook_text_clean.txt"

with open(input_file, "r", encoding="utf-8") as f:
    lines = f.readlines()

clean_lines = []

for line in lines:
    line = line.strip()

    if not line:
        continue

    # 去掉纯数字页码
    if re.fullmatch(r"\d+", line):
        continue

    # 去掉过短无意义行，可按实际情况调整
    if len(line) <= 1:
        continue

    clean_lines.append(line)

with open(output_file, "w", encoding="utf-8") as f:
    f.write("\n".join(clean_lines))

print("文本清洗完成")