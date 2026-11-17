import json, sys, re, subprocess
r = json.load(open(sys.argv[1]))
reached = {(d['module'], d['qual']) for d in r['defs'] if d['prod']}
mods_prod = {n for n, m in r['modules'].items() if m['prod']}
rows = [d for d in r['defs'] if not d['prod'] and not d['cli'] and not d['test'] and d['module'] in mods_prod
        and (d['parent'] is None or (d['module'], d['parent']) in reached)]
for n, m in sorted(r['modules'].items()):
    if not m['prod'] and not m['cli'] and not m['test']:
        rows.append({"module": n, "qual": "<module>", "kind": "module", "line": 1, "lines": m['lines']})
json.dump(rows, open(sys.argv[2], "w"), indent=1)
for d in rows:
    print(f"{d['module']}:{d['line']} {d['qual']} {d['kind']} {d['lines']}")
print("TOTAL", sum(d['lines'] for d in rows), len(rows))
