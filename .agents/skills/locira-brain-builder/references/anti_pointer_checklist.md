# Anti-Pointer Checklist & Callosa Alignment Rules

Every memory in an offline Locira brain must pass the **Airplane-Mode Test**:
> *If the agent is in a basement with zero internet and only this memory, can it compute the exact right answer?*

If the answer is **no**, rewrite the memory to embed the missing numbers, equations, or rules.

## Concrete Bad vs Good Examples

| Domain | BAD (Pointer / Hollow Reminder) | GOOD (100% Offline Self-Contained) |
| :--- | :--- | :--- |
| **Ham Radio** | "Always check the FCC Part 97 band plan chart before transmitting USB near the upper edge of 20m." | "On 20m (14.000–14.350 MHz), keep a 3 kHz USB carrier at or below **14.347 MHz** so carrier + 3 kHz sideband stays inside the band edge. General phone is **14.225–14.350 MHz**; Extra adds **14.150–14.225 MHz**. Use **LSB below 10 MHz** (except 60m USB) and **USB at or above 10 MHz**." |
| **Coding** | "Look up SQLite Python 3.12 transaction docs when foreign keys aren't enforced." | "In Python 3.12+, calling `sqlite3.connect(path, autocommit=False)` opens an implicit transaction where `PRAGMA foreign_keys = ON` is silently ignored. Connect with `autocommit=True`, run `PRAGMA foreign_keys = ON`, verify `fetchone()[0] == 1`, then set `conn.autocommit = False`." |
| **Math** | "Use the Chinese Remainder Theorem / Euler's totient theorem from your number theory textbook." | "Euler's totient: if `gcd(a, n) = 1`, `a^phi(n) ≡ 1 (mod n)`, where `phi(n) = n * Π(1 - 1/p)` over distinct primes `p | n`. For prime `p`, `a^(p-1) ≡ 1 (mod p)`. Example: `phi(12) = 12*(1/2)*(2/3) = 4`, so `7^100 ≡ 7^(100 mod 4) = 7^0 ≡ 1 (mod 12)`." |
| **Medicine** | "Consult the anion-gap compensation chart for metabolic acidosis." | "In metabolic acidosis, check **Winter's formula**: expected `PaCO2 = 1.5 * [HCO3-] + 8 ± 2 mmHg`. Higher `PaCO2` indicates concomitant respiratory acidosis; lower indicates concomitant respiratory alkalosis. Anion gap `AG = Na+ - (Cl- + HCO3-)` (normal **8–12 mEq/L**); adjust for hypoalbuminemia by adding `2.5 * (4.0 - albumin)`." |
| **Physics** | "Refer to the rotational inertia table for rolling objects down an incline." | "Solid disk/cylinder `I = (1/2)MR^2`, solid sphere `I = (2/5)MR^2`, thin hoop `I = MR^2`, hollow sphere `I = (2/3)MR^2`. Rolling without slipping acceleration down incline angle `θ`: `a = g sin(θ) / (1 + I/(MR^2))`. Sphere (`1.4`) beats cylinder (`1.5`) beats hoop (`2.0`)." |

## Common Hollow Pointer Phrases to Reject / Rewrite

- `check the doc(s)` / `see documentation`
- `refer to (the) chart / table / band plan / manual`
- `consult (the) official / manual / reference`
- `look up (the)` / `see (the) official chart / band plan / documentation`
- Wikipedia citation brackets (`[1]`, `[citation needed]`)

## Operational Links & Local Endpoints to PRESERVE

Do **NOT** strip a URL or IP when the address itself is the actionable data:
- Local/LAN IPs, hostnames, and ports (`http://127.0.0.1:8777`, `http://192.168.1.50:8000/v1`, `10.x.x.x`, `172.16-31.x.x`, `.local`, `.lan`)
- Online tools, API endpoints, dashboards, status/news feeds, repo links, or curated lists paired with a clear description of what the link does
- **Always scrub credentials from URLs** (`?api_key=...`, `?token=...`, `user:pass@host`) while keeping the clean host/path intact.

## Callosa Neural Thalamus Alignment Checklist

1. **Title length:** `<= 10` words for Hook nodes, packed with exact technical anchors (`sqlite3`, `PaCO2`, `14.347 MHz`, `O(n log n)`).
2. **Zero boilerplate in prose:** Avoid `TRIGGER:`, `FAILURE:`, `FIX:`, `VERIFY:`, `#123` inside Hook text.
3. **Literals first:** Put critical numbers, hex constants, flags, units, and equations in the **first sentence** of Hook nodes so Callosa Tier-2 `check_literal_preservation` keeps them verbatim.
4. **Two-hop detail:** Put heavy tables and full derivations in the linked Deep Reference node (`--rel supports`) so subconscious whispers stay compact while `[walk #ID]` delivers complete offline mastery.
