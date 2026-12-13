F3 – KALIBRACIJA IN VALIDACIJA MODELA
Paket vsebuje:
- Koncna_faza.py
- E1_asfalt.xml
- mapo terrains/
- ključne CSV rezultate validacije
- to datoteko README.txt

Kalibrirani HYBRID baseline:
    python3 Koncna_faza.py --physics hybrid

NATIVE način:
    python3 Koncna_faza.py --physics native

PRIVZETE KALIBRIRANE NASTAVITVE
HYBRID:
- friction profile: LOW
- tangencialno MuJoCo trenje: mu = 0.01
- wheel damping: 0.0
- G4 ostane glavni vir modeliranega kotalnega upora in scrub momenta

NATIVE:
- uporablja originalni XML kontaktni profil in XML damping
- pogon je izveden preko regulatorja hitrosti koles iz iste reference v_cmd, omega_cmd

ROČNI IZBOR PROFILA
Primer:
    python3 Koncna_faza.py --physics hybrid --friction-profile low --wheel-damping 0.0

Dovoljeni friction profili:
    xml
    low
    zero

Kalibrirani HYBRID baseline je bil preverjen z:
- straight testom,
- pivot testom,
- COAST testom.

Pri COAST preizkusu je bil izmerjen pojemek približno 0.233–0.236 m/s^2,
kar se praktično ujema z:
    crr * g = 0.024 * 9.81 ≈ 0.235 m/s^2
Rezultati v mapi eksperimenti/ predstavljajo ključne validacijske preizkuse po izvedeni konsolidaciji in kalibraciji modela.

