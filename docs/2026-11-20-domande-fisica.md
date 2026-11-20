# Domande di fisica, 2026-11-20

Sommario della discussione tra Alessio e Claude prima della tappa 2 (notebook di ML da zero, φ⁴ O(2) in 3D).
Solo la fisica. Le referenze in fondo sono controllate su arXiv; dove qualcosa non è verificato è scritto.

**Convenzione**: in questo repo "modello XY" vuol dire la teoria φ⁴ O(2) (campo complesso φ con potenziale m²|φ|² + λ|φ|⁴).
Il modello XY su reticolo con |φ| = 1 è il suo limite λ → ∞.

## 1. Equilibrio e fuori equilibrio
- Le teorie descrivono anche situazioni fuori equilibrio; "all'equilibrio" è lo **strumento**: il path integral euclideo (o il peso di Boltzmann) calcola solo medie in uno stato stazionario: il vuoto a T = 0, lo stato di Gibbs ρ = e^(−βH)/Z a T > 0.
- Fuori equilibrio (quench, stato iniziale che non è il vuoto, termalizzazione) serve il **tempo reale**: formalismo di Schwinger-Keldysh (contorno chiuso avanti e indietro nel tempo).
- QFT a temperatura finita: le grandezze statiche escono dal path integral euclideo su S¹_β × R^d; i correlatori in tempo reale da Keldysh (con un tratto immaginario lungo β) o dalla continuazione analitica delle frequenze di Matsubara. L'idrodinamica è la teoria efficace della dinamica in tempo reale a grandi distanze vicino all'equilibrio.
- **Riduzione dimensionale**: a T > 0 i modi di Matsubara n ≠ 0 hanno un gap ~2πT; a distanze ≫ β resta il modo n = 0, cioè un modello classico in d dimensioni. Per questo le transizioni a T finita di una QFT in d+1 dimensioni stanno nelle classi di universalità classiche in d dimensioni (XY quantistico 2+1 a T finita → XY classico 2D, BKT).
- Per un sistema statistico classico il modello è **solo una misura di probabilità** (Gibbs); la dinamica si aggiunge a parte. Una dinamica stocastica rilassante è una scelta fisica legittima (sistema accoppiato a un bagno termico): Metropolis a singolo spin è una discretizzazione della dinamica di Glauber (**modello A** di Hohenberg-Halperin, parametro d'ordine non conservato), Kawasaki è il **modello B** (conservato).

### Correzione (domanda di Alessio: allora non aveva senso misurare la vita del domain wall?)
Aveva senso. "Il tempo del Monte Carlo è fittizio" era detto male:
- il notebook 05 misura una dinamica stocastica vera (modello A con Metropolis, modello B con Kawasaki), quella di un magnete accoppiato a un bagno, non l'evoluzione in tempo reale di una QFT;
- il contenuto universale sono gli **esponenti e le leggi di scala** (z, crescita dei domini, vita ∝ area o ∝ L^4), non i tempi assoluti in sweep, che dipendono dall'algoritmo;
- sarebbe sbagliato leggere come dinamica fisica il "tempo" di Wolff, che è solo un algoritmo per campionare l'equilibrio;
- esiste anche una lettura di equilibrio: con il reticolo letto come path integral euclideo, il tunnelling tra i due vuoti è lo splitting dei livelli della matrice di trasferimento, ~e^(−σL) (σ = tensione della parete).

## 2. Perché le condizioni al contorno periodiche
- Non sono obbligatorie. Non creano bordi: conservano l'invarianza per traslazioni (l'impulso resta un buon numero quantico) e danno correzioni di taglia finita ~e^(−L/ξ) lontano dal punto critico.
- Le condizioni libere o di Dirichlet aggiungono termini di superficie ~1/L e, al punto critico, una fisica di bordo propria (CFT con bordo).
- La periodicità nel **tempo immaginario** è imposta dalla traccia di Z (bosoni periodici, fermioni antiperiodici); nello spazio è una scelta. Un tempo reale periodico vorrebbe dire curve temporali chiuse.
- Un reticolo L³ tutto periodico, letto come QFT, è la teoria su un toro spaziale L × L a temperatura 1/L.

### Correzione (compattificazione: Alessio aveva ragione)
- Topologicamente: compattificare R a un punto dà S¹, e chiedere che il campo si annulli nel punto all'infinito equivale a lavorare su (0,1) con il campo nullo ai bordi. In d dimensioni [0,1]^d con tutto il bordo identificato a un punto è S^d. Dirichlet su una scatola = campi su S^d fissati in un punto. Avevo scritto il contrario, sbagliando.
- La differenza con il toro è **geometrica**, non topologica: sul reticolo quel "punto" è tutto il bordo, ~L^(d−1) siti; la geometria è piatta e con spigoli, non una sfera rotonda, e l'invarianza per traslazioni si perde. Da qui le correzioni ~1/L contro ~e^(−L/ξ) del toro. Tutte e due convergono a R^d, il toro più in fretta.
- Lo spazio naturale di una CFT è S^(d−1) × R (quantizzazione radiale: energie sul cilindro = dimensioni degli operatori), ma su una sfera rotonda non esiste un reticolo regolare raffinabile.

### Fuzzy sphere
Zhu, Han, Huffman, Hofmann, He, [arXiv:2210.13482](https://arxiv.org/abs/2210.13482) (PRX 13, 021009, 2023):
- fermioni nel livello di Landau più basso su una sfera con un monopolo magnetico al centro: N = 2s+1 orbitali, la sfera è "sfocata" (coordinate non commutative) e il cutoff è N, non un passo reticolare;
- la simmetria di rotazione SO(3) è **esatta** a ogni N (un reticolo la romperebbe);
- con un'interazione densità-densità e un campo trasverso il modello ha una transizione nella classe di Ising 3D; diagonalizzando l'Hamiltoniana (2+1 dimensioni, S² × tempo) a N piccoli (fino a ~16) lo spettro E_n − E_0 ∝ Δ_n dà le dimensioni degli operatori, cioè la corrispondenza stato-operatore vista direttamente;
- trovano 13 primari pari e 2 dispari prima non noti. Seguiti: coefficienti OPE ([2303.08844](https://arxiv.org/abs/2303.08844)), correlatori a quattro punti ([2306.04681](https://arxiv.org/abs/2306.04681)), Wilson-Fisher O(N) su doppio strato ([2312.04047](https://arxiv.org/abs/2312.04047)).

## 3. Flusso RG a T = 0
Si varia la scala a cui si guarda, non la temperatura:
1. correlatori G(r) con a ≪ r ≪ L: r piccolo = UV, r grande = IR; un accoppiamento efficace g(μ = 1/r) definito da un osservabile dà il flusso;
2. step scaling: la taglia L come scala, μ = 1/L, confronto L e 2L (Lüscher);
3. Monte Carlo RG: block-spin sulle configurazioni (Swendsen).

## 4. Teoria continua lontano dal punto critico
- "Vicino al punto critico" vale in unità del reticolo. Una massa fisica m qualsiasi si ottiene con a → 0 a m fisso, cioè ξ/a = 1/(ma) → ∞, avvicinandosi a T_c lungo una linea di fisica costante, (T − T_c) ∝ (ma)^(1/ν).
- Il continuo ottenuto è "punto fisso UV + deformazioni rilevanti con coefficienti finiti".
- φ⁴ O(2) in 3D nel continuo è super-rinormalizzabile (λ ha dimensione di massa): punto fisso UV **libero**, flusso nell'IR verso Wilson-Fisher. L'XY su reticolo (λ = ∞) dà solo Wilson-Fisher + deformazione termica; per tutto il flusso libero → WF si simula φ⁴ su reticolo con λ piccolo. Il modo radiale |φ| esiste in φ⁴ ed è congelato nell'XY: per questo il progetto usa φ⁴.

## 5. Il raggio del cerchio euclideo
- β è una scala: a distanze ≪ β il sistema non sente il cerchio, a distanze ≫ β si riduce di dimensione; la taglia finita è uno strumento RG legittimo.
- La teoria su S¹_β è lo stato termico a T = 1/β se quel cerchio si legge come tempo; la stessa cosa si legge come teoria a T = 0 su un cerchio **spaziale** di lunghezza β. Due letture dello stesso oggetto.
- Fluttuazioni termiche e quantistiche non sono indipendenti: nel path integral c'è un solo tipo di fluttuazione. "Termico" = modo n = 0, "quantistico" = modi n ≠ 0, che alzando T prendono un gap.
- Nel 3D XY classico la "T" del modello è un accoppiamento, non questa β.

## 6. La scala a cui si rompe la simmetria 1-forma
- Nella fase rotta (m² < 0) il bosone compatto θ ha la U(1) 0-forma (shift) e la U(1) 1-forma di avvolgimento, ∮ dθ/2π; gli oggetti carichi sono le linee di mondo dei vortici.
- È **emergente**: i vortici sono particelle dinamiche con un nucleo dove |φ| → 0, di taglia ~1/m_H (m_H = massa del modo radiale). Dove ci sono vortici dθ non è chiusa: la simmetria è rotta esplicitamente, come la 1-forma elettrica di Maxwell da cariche dinamiche.
- La scala: dove diventa conveniente creare coppie vortice-antivortice che schermano. Nella lingua duale (Higgs abeliano in fase di Coulomb) è lo string breaking del Wilson loop del fotone duale: il potenziale logaritmico cede quando l'energia supera ~2 M_vortice. È fissata da m_H e dalla massa dei vortici.
- La congettura di Alessio (la simmetria non viene distrutta ma inglobata in una struttura più grande) non ha, che io sappia, una risposta in letteratura: è una domanda di ricerca (copiata nel diario delle idee di ricerca della candidatura).

## 7. Cosa danno i due limiti, L → ∞ e a → 0
- Il reticolo non dice cose solo vicino al punto critico (punto 4); la corrispondenza è quantitativa, con barre d'errore.
- Solo L → ∞ (a fisso): il modello su reticolo in volume infinito, una teoria con cutoff; coincide con il continuo solo se ξ ≫ a.
- Solo a → 0 (L fisico fisso): la QFT continua su un toro di lato L. Utile: per una CFT gli spettri su toro e sfera danno le dimensioni degli operatori. Non è un'espansione attorno al punto critico.
- Tutti e due: di solito prima a → 0 con L/ξ fisso, poi L → ∞. Correzioni di reticolo ~a^ω (ω ≈ 0.79 per 3D XY, da ricontrollare), di taglia finita ~e^(−L/ξ) lontano dal punto critico e potenze al punto critico; si estrapola con fit di finite-size scaling.

## 8. Gauging al computer
- Gauging della U(1) 0-forma: variabili di link A_xμ, azione −J cos(θ_x − θ_{x+μ} − A_xμ) − β_g Σ_p cos F_p (Higgs abeliano su reticolo). β_g ~ 1/e² è una manopola continua: β_g = ∞ congela il gauge (XY senza gauging), β_g finito è la teoria con gauging.
- Gauging = sommare sui campi di fondo: con A fisso (twist al bordo, flusso inserito) si misura Z[A]; l'helicity modulus è la risposta a un twist. Rendere A dinamico è il gauging. Si calcolano tutti e due i lati.
- Simmetria 1-forma esatta: nella formulazione di Villain i vortici sono interi sulle plaquette; si possono vietare (simmetria esatta) o pesare con una fugacità regolabile. Formulazione di Villain modificata: Gorantla, Lam, Seiberg, Shao, [arXiv:2103.01257](https://arxiv.org/abs/2103.01257).
- Il gauging agisce sulla **teoria** (l'ensemble), non su una configurazione: si inserisce l'oggetto carico (linea di vortice / loop di 't Hooft, plaquette frustrate) e si confronta il suo valore medio nei due ensemble.

## Referenze (controllate su arXiv il 2026-11-20)
- Hofman, Iqbal, "Goldstone modes and photonization for higher form symmetries", [arXiv:1802.09512](https://arxiv.org/abs/1802.09512), SciPost Phys. 6, 006 (2019).
- Iqbal, McGreevy, "Mean string field theory: Landau-Ginzburg theory for 1-form symmetries", [arXiv:2106.12610](https://arxiv.org/abs/2106.12610), SciPost Phys. 13, 114 (2022).
- Córdova, Ohmori, Rudelius, "Generalized symmetry breaking scales and weak gravity conjectures", [arXiv:2202.05866](https://arxiv.org/abs/2202.05866), JHEP 11 (2022) 154.
- Gorantla, Lam, Seiberg, Shao, "A modified Villain formulation of fractons and other exotic theories", [arXiv:2103.01257](https://arxiv.org/abs/2103.01257).
- Zhu, Han, Huffman, Hofmann, He, fuzzy sphere, [arXiv:2210.13482](https://arxiv.org/abs/2210.13482).
- Gaiotto, Kapustin, Seiberg, Willett, "Generalized global symmetries" (2014): citata a memoria, non ricontrollata.
- 3D XY: β_c = 0.4541655(10) sul cubico semplice ([cond-mat/0504173](https://arxiv.org/abs/cond-mat/0504173)); ν = 0.6717(1) ([cond-mat/0605083](https://arxiv.org/abs/cond-mat/0605083)); φ⁴ migliorato: Hasenbusch, Török [cond-mat/9904408](https://arxiv.org/abs/cond-mat/9904408).
