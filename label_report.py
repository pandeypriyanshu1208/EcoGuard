from pathlib import Path

names = ['BIODEGRADABLE', 'CARDBOARD', 'GLASS', 'METAL', 'PAPER', 'PLASTIC']

prefixes = {
    'bio_': 'BIODEGRADABLE',
    'cardboard_': 'CARDBOARD',
    'glass_': 'GLASS',
    'metal_': 'METAL',
    'paper_': 'PAPER',
    'plastic_': 'PLASTIC'
}

stats = {
    name: {'MATCH': 0, 'WRONG': 0, 'EMPTY': 0}
    for name in names
}

folder = Path('natural_for_labeling')

for f in folder.glob('*.txt'):
    if f.name == 'classes.txt':
        continue

    expected = None

    for prefix, name in prefixes.items():
        if f.stem.startswith(prefix):
            expected = name
            break

    if expected is None:
        continue

    text = f.read_text().strip()

    if not text:
        stats[expected]['EMPTY'] += 1
        continue

    class_ids = [
        int(line.split()[0])
        for line in text.splitlines()
        if line.strip()
    ]

    expected_id = names.index(expected)

    if all(class_id == expected_id for class_id in class_ids):
        stats[expected]['MATCH'] += 1
    else:
        stats[expected]['WRONG'] += 1

print()
print('===== CORRECT NATURAL IMAGE LABEL REPORT =====')

for name in names:
    s = stats[name]
    print(
        f"{name}: "
        f"MATCH={s['MATCH']}, "
        f"WRONG={s['WRONG']}, "
        f"EMPTY={s['EMPTY']}"
    )
