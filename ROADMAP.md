# Roadmap

Piano dettagliato: `personal-cv-resume/applications/uva-amlab-iqbal/progetto-ml-simmetrie.md`. **Chiuso il 2026-11-21 per la candidatura**: notebook 01-12 (il 11, φ⁴, completato il 2026-11-22 e tenuto nel repo della candidatura: decisione di Alessio). Il resto è in "Dopo la candidatura".

## Tappa 0: setup
- [x] VS Code + uv + PyTorch, progetto
- [x] Funzione `energy` (Ising 2D, condizioni periodiche)
- [x] Test con `assert`
- [x] Repo su GitHub con primo commit

## Tappa 1: Ising 2D + ML (12-19 nov)
- [x] Metropolis con ΔE locale
- [x] Termalizzazione: E e M per sweep, scegliere quanti sweep scartare (CUT = 5000)
- [x] Energia, magnetizzazione, calore specifico, suscettività vs T e L (figure): `03_observables_vs_T_L.ipynb`
- [x] Verifica: T_c di Onsager ≈ 2.269 (picchi di c e χ si avvicinano a T_c con L; griglia in T rada vicino a T_c)
- [x] Algoritmo di Wolff vicino a T_c (+ test); figura `critical_slowing_down.png`: z ≈ 0.22-0.32 per Wolff, 1.4-1.5 per Metropolis
- [x] Classificatore di fase supervisionato (PyTorch, Z2-invariante; L = 8..64)
- [x] PCA / autoencoder non supervisionato + clustering (notebook 07)

## Tappa 2: gauge Z₂ in 3D (20 nov - 3 dic)
- [x] Simulazione gauge Z₂ 3D, Wilson loop (area/perimetro): `gauge.py` (Claude), notebook `08_gauge_z2_3d.ipynb` eseguito
- [x] Test di invarianza di gauge (`test_gauge.py`)
- [x] Simmetria 1-forma: flip di centro, Polyakov loop, ⟨|P|⟩ vs β per L = 4, 6, 8 (notebook 08, sezione 5)

## Tappa 2b: ML da zero e φ⁴ O(2) 3D (scelta di Alessio, 2026-11-20)
Fisica e scelte: [`docs/2026-11-20-domande-fisica.md`](docs/2026-11-20-domande-fisica.md). Struttura pronta (funzioni con docstring, ancora `NotImplementedError`).
- [x] Struttura: `numpy_ml.py` + `10_ml_from_scratch_numpy.ipynb`; `phi4.py` + `11_phi4_o2_3d.ipynb` (completato il 2026-11-22, nella radice)
- [x] ML da zero (numpy): gradient check, regressione logistica (spin grezzi 50%, input Z2-pari 84-91%) e MLP con backprop a mano (89%)
- [x] `12_three_paradigms_numpy.ipynb` (2026-11-21): i tre paradigmi in una pagina (classificatore su |m|, e; PCA + k-means; Q-learning su griglia 5x5), `gridworld_step` + test
- [x] ML da zero: PCA (corr(PC1, m) = 1.00) + k-means (3 cluster); RBM con CD-1 (e, |m| vicini al Monte Carlo, energia spostata di ~+0.04); Q-learning tabellare su Ising 3x3 (politica ottimale da 510/510 partenze)

## Consegna (3-5 dic)
- [x] README in inglese con figure (2026-11-21)
- [x] Pagina "cosa ho imparato / cosa non ha funzionato": sezione 5 del notebook 10 e riassunti dei notebook 04, 06
- [ ] Repo pubblico (decisione di Alessio, ancora privato), link in CV e lettera

## Dopo la candidatura
- [ ] CNN vs rete gauge-invariante sulle config gauge Z2 (ablazione)
- [x] φ⁴: azione, ΔS locale, Metropolis + overrelaxation + Wolff (numba) con test (λ = 0 gaussiano esatto, λ → ∞ = XY): `phi4.py` + `test_phi4.py` (2026-11-22)
- [x] φ⁴: verifica con l'XY, incroci di Binder a 2κ = β_c = 0.4541655 (cond-mat/0504173): notebook 11 eseguito; incroci U a 0.459-0.462, L·Υ a 0.449-0.452 (L = 4..12), compatibile a 10⁻²
- [x] φ⁴: |M|, χ, Binder, helicity modulus, |φ|, densità di vortici: implementati; vs κ per λ = 1 e ∞ a L = 8 (notebook 11). Ancora da fare: scansioni più fini e L maggiori per λ finito, κ_c(λ), ξ dal correlatore
- [ ] φ⁴: classificatore O(2)-invariante vs baseline (ablazione) + PCA

## Idee
- [x] Histogram reweighting (Ferrenberg-Swendsen 1988) dai dati a T = 2.27: c(T), χ(T) continui, picchi per ogni L (notebook 09)
- [ ] RBM del notebook 10: ancora sotto-addestrata a T = 3.5 (errore di ricostruzione in calo a 300 epoche); più epoche o PCD, controllo della termalizzazione delle catene
- [ ] Reweighting: multi-istogramma su tutte le T, h ≠ 0 e zeri di Lee-Yang, Wang-Landau per g(E)
- [x] Eccitazioni a vita lunga (`05_long_lived_excitations.ipynb`): locale ~3 sweep, dominio ∝ area, nastro avvolto ~L^4, onda conservata (Kawasaki) τ ∝ 1/k²
- [ ] Dopo la candidatura: φ⁴ con link di gauge e β_g (Higgs abeliano, dualità particella-vortice), fugacità dei vortici (Villain), scala di rottura della 1-forma; U(1) compatta; rete che impara una carica conservata; diffusione su config di Ising
- [ ] Entropia termodinamica S(T) da c: S(T) = ln 2 - ∫_T^∞ c/T' dT', confronto con l'esatto di Onsager
- [ ] Entropia di entanglement della catena quantistica 1D in campo trasverso (duale dell'Ising 2D classico): a T_c cresce come (c/3) log L con c = 1/2
- [ ] Mutua informazione classica tra due metà del reticolo (analogo classico dell'entanglement), vs T e L
- [ ] Classificatore Z2-invariante per costruzione (output simmetrizzato f(s) + f(-s), o input invarianti) invece dell'augmentation
- [ ] Classificatore: uscita media vs T per vari L, incrocio a 0.5 come stima di T_c e scaling con L; cosa ha imparato la rete (pesi del primo strato ~ |m|?)
- [ ] Eccitazioni a vita lunga: misurare z del nastro avvolto con più L e più run; esponente di Allen-Cahn a varie T; esperimenti analoghi (stringhe, loop di Wilson) nel gauge Z2 3D (simmetria 1-form)
- [ ] Metropolis z preciso a T_c: serie molto più lunghe (z atteso 2.17, misurato 1.4-1.5 con 15000 sweep)

## Decisioni e cose provate
- Chi scrive il codice: fino al 2026-11-19 la fisica la scriveva Alessio e Claude faceva il contorno; dal 2026-11-20 (scelta di Alessio) Claude scrive tutto, Alessio controlla, studia e fa domande.
- Layout `src/` (pacchetto installabile) provato all'inizio, poi abbandonato il 2026-11-12: per un progetto di una persona con pochi file è più semplice tutto nella cartella principale.
- Python 3.12 invece del 3.14 di sistema, per compatibilità delle librerie. CPU: la GPU MX150 (2 GB) è troppo piccola.
- Bug noto (Alessio, 2026-11-12): in alcune simulazioni lo stato iniziale era inizializzato male. Prima della termalizzazione, ricontrollare l'inizializzazione (caldo = spin casuali, freddo = tutti allineati) e rifare le simulazioni coinvolte.
- Analisi e grafici di `03_observables_vs_T_L.ipynb` (blocchi/jackknife, curve di Onsager) sono tooling di Claude; la fisica resta di Alessio. L'analisi usa la partenza fredda: per L=64, T=1.0 e 1.5 la partenza calda resta in uno stato a strisce (metastabilità del toro, non un bug). Griglia in T rada vicino a T_c (2.2, 2.27, 2.35): aggiungere punti per i picchi.

## Log
- 2026-11-22: φ⁴ O(2) 3D completato: `phi4.py` (azione, ΔS locale, Metropolis, overrelaxation, Wolff embedding O(2), osservabili incl. helicity modulus e densità di vortici; numba) + `test_phi4.py` (11 test: gaussiano λ=0 esatto, XY λ=∞ vs I1/I0, Wolff = Metropolis, helicity vs differenze finite); notebook 11 spostato da `later/` ed eseguito: Binder e L·Υ si incrociano entro ~0.007 da β_c = 0.4541655 (L = 4-12), U* ≈ 0.38-0.39; scansione λ = 1 vs ∞ (χ, Υ, vortici). Resta il classificatore O(2)-invariante.
- 2026-11-21: progetto chiuso per la candidatura (notebook 01-10 e 12). Nuovo `12_three_paradigms_numpy.ipynb` (supervised: raw spins 50%, (|m|, e) 90%; unsupervised: PC1 = m, 3 cluster; RL: Q-learning su griglia 5x5, 24/24 cammini minimi) + `gridworld_step` e test; notebook 10 ri-eseguito senza errori; φ⁴ (`phi4.py`, notebook 11) spostato in `later/`; README con figure. Repo ancora privato.
- 2026-11-20: notebook 10 (ML da zero in numpy) implementato ed eseguito: `numpy_ml.py` + `test_numpy_ml.py` (gradient check, PCA, k-means, RBM, ambiente Ising 3x3, Q-learning vs BFS). La sola energia per sito (91%) batte l'MLP sugli spin grezzi (89%). Ricompensa -ΔE pura non distingue i cammini (si telescopizza): serve un costo per passo.
- 2026-11-20: simmetria 1-forma nel notebook 08: `center_transform` e `polyakov_loop` in `gauge.py`, test (azione e loop contraibili invariati, P → −P, una trasformazione di gauge non lo fa); ⟨|P|⟩ ~ 1/L nella fase confinata e → 1 in quella deconfinata, due vuoti degeneri P = ±1 a β = 1. Distinzione chiarita: invarianza di gauge = ridondanza, simmetria 1-forma = simmetria fisica.
- 2026-11-20: `gauge.py` (Metropolis sui link, Wilson loop, trasformazione di gauge) + `test_gauge.py` (5 test: ΔS locale = globale, invarianza esatta, tanh β) + notebook 08 eseguito (L=8): plaquette a β_c 0.949 (freddo) / 0.955 (caldo) contro 0.9486 dalla dualità con Ising 3D, accordo entro ~0.5% a L=8; β=0.4 legge dell'area con σ ≈ 0.9 ± 0.1 (strong coupling 0.97); β=1 legge del perimetro. Da fare: ablazione CNN vs rete gauge-invariante, rapporti di Creutz, più L.
- 2026-11-20: domande di fisica di Alessio riassunte in `docs/2026-11-20-domande-fisica.md` (con due correzioni: dinamica di Metropolis = modello A, quindi il notebook 05 è fisico; Dirichlet su scatola = S^d, Alessio aveva ragione). Struttura della tappa 2b: `numpy_ml.py` + notebook 10 (supervised, unsupervised + generativo, RL), `phi4.py` + notebook 11 (φ⁴ O(2) 3D, "XY" = φ⁴ in questo repo).
- 2026-11-20: da oggi Claude scrive tutto (scelta di Alessio), CLAUDE.md aggiornato. Notebook 09 + `analysis.reweight` + `test_analysis.py` (esatto su 4x4): reweighting dalle serie Wolff a T = 2.27; χ_max ∝ L^1.72, incroci di Binder 2.265-2.270, T_c dal fit 1/L dei picchi di χ 2.264; finestra 1/√N, a L = 64 fallisce già a ΔT = ±0.07.
- 2026-11-19: `08_gauge_z2_3d.ipynb` (scheletro di Claude: termalizzazione, plaquette vs beta, test di invarianza di gauge, Wilson loop area/perimetro; ablazione ML da fare). Aspetta `gauge.py` di Alessio (contratto delle funzioni nella prima cella).
- 2026-11-15: ristrutturato nello stile di Iqbal/Zhdanov: `models.py` (classi nn.Module, baseline vs invariante con un flag), `training.py` (fit condiviso), `train_classifier.py` (argparse, riproduce le figure), `test_models.py` (invarianza Z2 e traslazioni, 9 test); notebook 04 e 06 importano il codice condiviso; README con tabelle file | purpose.
- 2026-11-14: notebook 07: PCA (PC1 = m), autoencoder 2D, k-means + silhouette: 3 cluster (+m0, -m0, disordinato) = 2 fasi modulo Z2. Da non standardizzare PC2 (rumore).
- 2026-11-14: `dataset.py` con train/val/test (60/20/20 nel tempo); notebook 04 aggiornato (val per le curve, test una volta); notebook 06: reti libere ~91% e overfitting, |m| a mano 94%, rete invariante per traslazione + Z2 con 13 parametri 94%; niente grokking con weight decay; rumore (batch, dropout) non aiuta.
- 2026-11-13: classificatore per L = 8, 16, 32, 64: accuratezza sul test 82%, 88%, 91%, 96%; incrocio a 0.5 a T = 2.26-2.30; curve di apprendimento (loss train/test, accuratezza per epoca): overfitting dopo ~3-5 epoche.
- 2026-11-13: notebook 04 sistemato (L, nomi X_train/X_test, batch 64, rimescolamento) e reso Z2-invariante (sigmoid((f(s)+f(-s))/2)); L=32: accuratezza sul test 92%, uscita 0.5 a T ≈ 2.27 (`figures/classifier_output.png`).
- 2026-11-13: `dataset.py` per il classificatore (split nel tempo, augmentation Z2); notebook 05 sulle eccitazioni a vita lunga (Kawasaki scritto da Claude nel notebook, su richiesta) con figure `domain_lifetime`, `stripe_vs_square`, `conserved_diffusion`.
- 2026-11-13: Wolff (Alessio) + test; `analysis.py` (tau_int), `critical_slowing_down.py` e figura: Wolff z ≈ 0.2-0.3, Metropolis z ≈ 1.4-1.5 (sottostimato: 15000 sweep con tau ≈ 280 a L=64 sono pochi; letteratura 2.17).
- 2026-11-13: progetto riorganizzato e tradotto in inglese: `simulate.py`, `make_gifs.py`, notebook numerati `01_`..`03_` (uniti `esplora` e i due `visualizza`), dati rinominati `ising_*.npz`, README in inglese; cancellati `data/vecchi_*`.
- 2026-11-13: `03_observables_vs_T_L.ipynb` (eseguito) + `figures/`: e, |m|, c, χ vs T per L=8..64 con barre jackknife, curve di Onsager, scelta di CUT dalle curve caldo/freddo.
- 2026-11-12: struttura appiattita (niente `src/`, `tests/`, `script/`, `notebooks/`): tutti i file nella cartella principale.
- 2026-11-12: annotato il bug dello stato iniziale (da ricontrollare prima della termalizzazione).
- 2026-11-10: setup; `energy`, `energy_density`, test con assert; visualizzazione di spin ed energia dei link nel notebook.
