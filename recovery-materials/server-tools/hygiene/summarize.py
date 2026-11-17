import json, sys
r = json.load(open(sys.argv[1]))
print("== modules not prod-reached")
for n, m in sorted(r['modules'].items()):
    if not m['prod']:
        print(f"  {n:45s} {m['lines']:5d} cli={m['cli']} test={m['test']}")
reached = {(d['module'], d['qual']) for d in r['defs'] if d['prod']}
mods_prod = {n for n, m in r['modules'].items() if m['prod']}
rows = [d for d in r['defs'] if not d['prod'] and d['module'] in mods_prod
        and (d['parent'] is None or (d['module'], d['parent']) in reached)]
print("== non-prod defs in prod-reached modules")
for d in sorted(rows, key=lambda d: (d['module'], d['line'])):
    print(f"  {d['module']}:{d['line']} {d['qual']} [{d['kind']}] {d['lines']} cli={d['cli']} test={d['test']}")
for label, f in (("dead(no cli,no test)", lambda d: not d['cli'] and not d['test']),
                 ("test-only", lambda d: not d['cli'] and d['test']), ("cli", lambda d: d['cli'])):
    sel = [d for d in rows if f(d)]
    print(label, "defs", len(sel), "lines", sum(d['lines'] for d in sel))
