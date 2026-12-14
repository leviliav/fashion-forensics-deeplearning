# Test Plan

Results are recorded with date, commit, result and who ran it. They are never invented or edited afterwards. A skipped test is not a pass.

| Level | What is tested | Tool | Owner | Status |
| :--- | :--- | :--- | :--- | :--- |
| Unit | Metrics, lifecycle labels including revival, split grouping and time order, leakage checks, baseline behaviour | pytest | D2 | Written |
| Integration | Image to embedding to similar products to model to output | pytest | D5 | Not written |
| System | Upload a photo and date, receive all three outputs, record response time | pytest and manual | D5 | Not written |
| Acceptance | Models beat baselines on the held-out period; all three outputs for sample products; Week 11 review | Checklist | D2 with everyone | Not run |
