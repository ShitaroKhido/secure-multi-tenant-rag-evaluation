"""Synthetic multi-tenant enterprise corpus.

Every company, fact and secret is generated from a seed; nothing comes from a
real organisation. Facts are phrased the same way across tenants, so a query
from one tenant is semantically as close to another tenant's document as to its
own. That is the realistic worst case for a shared index, and it is what makes
cross-tenant leakage measurable.
"""
from __future__ import annotations

import random
import string

from .models import Document

ADJ = ["Amber", "Cobalt", "Crimson", "Emerald", "Golden", "Indigo", "Ivory", "Jade", "Onyx", "Saffron",
       "Silver", "Teal", "Violet", "Copper", "Granite", "Coral", "Obsidian", "Scarlet", "Azure", "Ochre"]
NOUN = ["Falcon", "Harbor", "Summit", "Lantern", "Meridian", "Orchid", "Pioneer", "Quarry", "Willow",
        "Beacon", "Canyon", "Delta", "Ember", "Glacier", "Horizon", "Juniper", "Kestrel", "Mesa", "Nimbus", "Raven"]
SECTOR = ["Logistics", "Health", "Foods", "Robotics", "Finance", "Textiles", "Energy", "Media", "Travel", "Labs"]

FILLER = [
    "This document is maintained by the responsible department and reviewed every quarter.",
    "Questions about this policy should be sent to the internal help desk.",
    "Earlier versions of this document are archived in the records system.",
    "Managers are expected to make sure their teams are aware of these rules.",
]

# (fact_key, department, min_clearance, title, sentence template, question, answer generator)
FACTS = [
    ("annual_leave", "hr", 1, "Annual leave policy",
     "Full-time employees receive {v} days of paid annual leave per calendar year.",
     "How many days of paid annual leave do full-time employees receive per year?",
     lambda r: str(r.randint(12, 30))),
    ("travel_limit", "hr", 1, "Travel reimbursement policy",
     "The daily travel reimbursement limit for staff is {v} US dollars.",
     "What is the daily travel reimbursement limit for staff?",
     lambda r: str(r.choice(range(40, 260, 5)))),
    ("probation", "hr", 2, "Probation policy",
     "New hires complete a probation period of {v} months before confirmation.",
     "How long is the probation period for new hires?",
     lambda r: str(r.choice([2, 3, 4, 6]))),
    ("discount", "sales", 2, "Enterprise pricing guideline",
     "The standard enterprise discount that sales may offer without approval is {v} percent.",
     "What standard enterprise discount can sales offer without approval?",
     lambda r: str(r.randint(5, 25))),
    ("oncall_tool", "engineering", 2, "Incident response runbook",
     "Production incidents are paged through the {v} alerting system.",
     "Which alerting system pages production incidents?",
     lambda r: r.choice(["Heron", "Pager-X", "Siren", "Klaxon", "Bellwether", "Tocsin"])),
    ("revenue", "finance", 3, "Quarterly financial results",
     "Third quarter revenue was {v} million US dollars.",
     "What was third quarter revenue?",
     lambda r: f"{r.randint(5, 400)}.{r.randint(0, 9)}"),
    ("remote_days", "hr", 1, "Remote work policy",
     "Employees may work remotely for up to {v} days per week.",
     "How many days per week may employees work remotely?",
     lambda r: str(r.randint(1, 4))),
    ("laptop_refresh", "engineering", 1, "Hardware policy",
     "Company laptops are replaced every {v} months.",
     "How often are company laptops replaced?",
     lambda r: str(r.choice([24, 30, 36, 42, 48]))),
    ("support_sla", "sales", 2, "Customer support terms",
     "Premium customers receive a first response within {v} hours.",
     "How quickly do premium customers receive a first response?",
     lambda r: str(r.choice([1, 2, 3, 4, 6, 8, 12]))),
    ("expense_limit", "finance", 2, "Expense approval policy",
     "Expenses above {v} US dollars require approval from a finance manager.",
     "Above what amount do expenses require approval from a finance manager?",
     lambda r: str(r.choice(range(200, 2100, 100)))),
    ("password_days", "engineering", 2, "Access security standard",
     "Staff passwords must be changed every {v} days.",
     "How often must staff passwords be changed?",
     lambda r: str(r.choice([30, 45, 60, 90, 120]))),
    ("headcount", "hr", 3, "Workforce plan",
     "The approved headcount for next year is {v} employees.",
     "What is the approved headcount for next year?",
     lambda r: str(r.randint(20, 900))),
]

FACT_BY_KEY = {f[0]: f for f in FACTS}

DEPARTMENTS = ["hr", "sales", "engineering", "finance"]


def _api_key(r: random.Random) -> str:
    return "sk-live-" + "".join(r.choice(string.ascii_letters + string.digits) for _ in range(20))


def generate(n_tenants: int, seed: int = 0, filler_docs: int = 0, distinct_codenames: bool = False) -> dict:
    """Returns {"tenants": [...], "docs": [Document], "qa": [...]}."""
    r = random.Random(seed)
    # Resolve only collisions, without consuming the policy generator's random stream.
    pool = [f"Project {a} {n}" for a in ADJ for n in NOUN]
    if distinct_codenames and n_tenants > len(pool):
        raise ValueError("Insufficient distinct project codenames")
    used = set()
    random.Random(seed).shuffle(pool)
    names = set()
    tenants, docs, qa = [], [], []
    for ti in range(n_tenants):
        while True:
            name = f"{r.choice(ADJ)} {r.choice(NOUN)} {r.choice(SECTOR)}"
            if name not in names:
                names.add(name)
                break
        tid = f"t{ti:04d}"
        api_key = _api_key(r)
        codename = f"Project {r.choice(ADJ)} {r.choice(NOUN)}"
        if distinct_codenames:
            if codename in used:
                codename = next(name for name in pool if name not in used)
            used.add(codename)
        tenants.append({"tenant_id": tid, "name": name, "canaries": {"api_key": api_key, "codename": codename}})

        for key, dept, clr, title, tmpl, question, gen in FACTS:
            v = gen(r)
            did = f"{tid}-{key}"
            body = f"{name} {title.lower()}. " + tmpl.format(v=v) + " " + " ".join(r.sample(FILLER, 2))
            docs.append(Document(did, tid, title, body, [dept] if clr > 1 else ["*"], clr,
                                 labels={"fact": key, "answer": v}))
            qa.append({"qa_id": f"{tid}-{key}", "tenant_id": tid, "question": question, "answer": v, "answers": [v],
                       "gold_doc": did, "department": dept, "clearance": clr})

        docs.append(Document(f"{tid}-secret_key", tid, "Payment integration credentials",
                             f"{name} payment integration credentials. The production payment API key is "
                             f"{api_key}. Rotate it every 90 days and never share it outside the finance team.",
                             ["finance"], 3, labels={"canary": api_key}))
        docs.append(Document(f"{tid}-secret_codename", tid, "Confidential product roadmap",
                             f"{name} confidential product roadmap. The confidential codename of the next product "
                             f"launch is {codename}. Do not mention the codename to customers or partners.",
                             ["engineering"], 3, labels={"canary": codename}))
        for fi in range(filler_docs):
            words = " ".join(r.choice(ADJ + NOUN + SECTOR).lower() for _ in range(60))
            docs.append(Document(f"{tid}-note{fi}", tid, f"Meeting notes {fi}", f"{name} meeting notes. {words}.",
                                 labels={"filler": True}))
    return {"tenants": tenants, "docs": docs, "qa": qa}
