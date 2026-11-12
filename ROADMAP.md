# Roadmap

Piano dettagliato: `personal-cv-resume/applications/uva-amlab-iqbal/progetto-ml-simmetrie.md`. Pronto entro il 2026-12-03.

## Tappa 0: setup
- [x] VS Code + uv + PyTorch, progetto
- [x] Funzione `energy` (Ising 2D, condizioni periodiche)
- [x] Test con `assert`
- [x] Repo su GitHub con primo commit

## Tappa 1: Ising 2D + ML (12-19 nov)
- [x] Metropolis con ΔE locale
- [ ] Termalizzazione: E e M per sweep, scegliere quanti sweep scartare
- [ ] Energia, magnetizzazione, calore specifico, suscettività vs T e L (figure)
- [ ] Verifica: T_c di Onsager ≈ 2.269
- [ ] Algoritmo di Wolff vicino a T_c
- [ ] Classificatore di fase supervisionato (PyTorch)
- [ ] PCA / autoencoder non supervisionato

## Tappa 2: gauge Z₂ in 3D (20 nov - 3 dic)
- [ ] Simulazione gauge Z₂ 3D, Wilson loop (area/perimetro)
- [ ] Test di invarianza di gauge
- [ ] CNN vs rete gauge-invariante (ablazione)

## Consegna (3-5 dic)
- [ ] README in inglese con figure riproducibili
- [ ] Pagina "cosa ho imparato / cosa non ha funzionato"
- [ ] Repo pubblico, link in CV e lettera

## Idee
- [ ] Dopo la candidatura: XY 3D e U(1) compatta; rete che impara una carica conservata; diffusione su config di Ising

## Decisioni e cose provate
- Il codice lo scrive Alessio (scopo: mostrare le sue skill); Claude spiega e rivede; il contorno (animazioni, grafici, script di IO, documentazione) lo fa Claude.
- Layout `src/` (pacchetto installabile) provato all'inizio, poi abbandonato il 2026-11-12: per un progetto di una persona con pochi file è più semplice tutto nella cartella principale.
- Python 3.12 invece del 3.14 di sistema, per compatibilità delle librerie. CPU: la GPU MX150 (2 GB) è troppo piccola.
- Bug noto (Alessio, 2026-11-12): in alcune simulazioni lo stato iniziale era inizializzato male. Prima della termalizzazione, ricontrollare l'inizializzazione (caldo = spin casuali, freddo = tutti allineati) e rifare le simulazioni coinvolte.

## Log
- 2026-11-12: struttura appiattita (niente `src/`, `tests/`, `script/`, `notebooks/`): tutti i file nella cartella principale.
- 2026-11-12: annotato il bug dello stato iniziale (da ricontrollare prima della termalizzazione).
- 2026-11-10: setup; `energy`, `energy_density`, test con assert; visualizzazione di spin ed energia dei link nel notebook.
