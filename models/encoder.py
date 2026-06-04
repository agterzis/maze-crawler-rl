"""
models/encoder.py
=================
CNN Backbone — Spatial Feature Extractor

Αυτό είναι το ΘΕΜΑ 1 της εργασίας: Deep Convolutional Neural Networks.

Τι κάνει αυτό το module:
    Παίρνει ως είσοδο τον observation tensor (14, 20, 20) που φτιάξαμε
    στο env/observation.py και βγάζει ένα feature vector (256,).

    Με απλά λόγια: "διαβάζει" τον χάρτη και συμπυκνώνει όλη την
    πληροφορία σε ένα διάνυσμα που μπορεί να χρησιμοποιηθεί για
    αποφάσεις.

Γιατί CNN και όχι MLP;
    Ένα απλό MLP (πολυεπίπεδο perceptron) θα "έβλεπε" τα 14×20×20 = 5600
    στοιχεία σαν ένα μακρύ, επίπεδο vector — χωρίς να ξέρει ποια είναι
    γειτονικά. Ένα CNN, αντίθετα, εφαρμόζει φίλτρα που εξετάζουν τοπικές
    περιοχές (π.χ. 3×3 κελιά γύρω από κάθε σημείο), κάτι που είναι φυσικό
    για χωρικά δεδομένα όπως εικόνες ή — στην περίπτωσή μας — maze grids.
"""

import torch
import torch.nn as nn


# ── Τι είναι ένα Convolutional Layer; ─────────────────────────────────────────
#
# Ένα Conv2d layer εφαρμόζει ένα "φίλτρο" (kernel) πάνω στον input.
# Το φίλτρο είναι ένας μικρός πίνακας βαρών (π.χ. 3×3) που "σαρώνει"
# (slides) πάνω σε ολόκληρο τον input.
#
# Σε κάθε θέση, υπολογίζει το εσωτερικό γινόμενο (dot product) μεταξύ
# του φίλτρου και της τοπικής περιοχής — αυτό δίνει μία τιμή στον output.
#
# Αν έχουμε 32 φίλτρα → 32 "feature maps" στον output.
# Κάθε feature map μαθαίνει να ανιχνεύει κάτι διαφορετικό:
#   π.χ. ένα φίλτρο μπορεί να ανιχνεύει "ανοιχτός διάδρομος προς βορρά"
#        ένα άλλο "crystal κοντά στον scout"
#        ένα άλλο "εχθρός στη γειτονιά του factory"
#
# Παράμετροι που επιλέγουμε:
#   in_channels  : πόσα channels έχει ο input (14 στην αρχή)
#   out_channels : πόσα φίλτρα θέλουμε (= πόσα features μαθαίνουμε)
#   kernel_size  : μέγεθος φίλτρου — 3×3 βλέπει άμεσους γείτονες
#   padding      : προσθέτει μηδενικά στις άκρες ώστε ο output να έχει
#                  ίδιο μέγεθος με τον input (same padding)
#   stride       : πόσα βήματα μετακινείται το φίλτρο κάθε φορά
#                  stride=1 → ίδιο μέγεθος output
#                  stride=2 → μισό μέγεθος output (downsampling)


class CNNEncoder(nn.Module):
    """
    CNN Backbone για spatial encoding του maze observation.

    Αρχιτεκτονική (input → output shape):
        (batch, 14, 20, 20)  →  Conv1  →  (batch, 32, 20, 20)
        (batch, 32, 20, 20)  →  Conv2  →  (batch, 64, 20, 20)
        (batch, 64, 20, 20)  →  Conv3  →  (batch, 64, 10, 10)   ← μισό μέγεθος
        (batch, 64, 10, 10)  →  Conv4  →  (batch, 128, 5,  5)   ← μισό ξανά
        (batch, 128, 5, 5)   →  Flatten →  (batch, 3200)
        (batch, 3200)        →  Linear  →  (batch, feature_dim)

    Args:
        in_channels  : channels του input tensor (default: 14)
        feature_dim  : μέγεθος του output feature vector (default: 256)
    """

    def __init__(self, in_channels: int = 14, feature_dim: int = 256):
        super().__init__()

        self.feature_dim = feature_dim

        # ── Block 1: Τοπικά patterns (3×3 γειτονιά) ──────────────────────────
        #
        # Εδώ το CNN "βλέπει" μικρές τοπικές δομές:
        #   - υπάρχει τοίχος αριστερά/δεξιά/πάνω;
        #   - υπάρχει crystal στο γειτονικό κελί;
        #
        # kernel_size=3, padding=1 → "same" convolution: το output έχει
        # ίδιο spatial size με τον input (20×20 → 20×20).
        #
        # BatchNorm2d: κανονικοποιεί τις τιμές σε κάθε batch.
        #   Γιατί το χρειαζόμαστε; Χωρίς normalization, οι τιμές μπορεί
        #   να γίνουν πολύ μεγάλες ή πολύ μικρές κατά το training,
        #   κάνοντας το δίκτυο δύσκολο να εκπαιδευτεί.
        #   Με BatchNorm: σταθερότερο training, γρηγορότερη σύγκλιση.
        #
        # ReLU (Rectified Linear Unit): η activation function.
        #   Απλή ιδέα: f(x) = max(0, x)
        #   Γιατί; Χωρίς non-linearity, πολλά stacked layers είναι
        #   ισοδύναμα με ένα layer. Το ReLU εισάγει μη-γραμμικότητα
        #   ώστε το δίκτυο να μπορεί να μάθει σύνθετες σχέσεις.
        #
        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        # Shape μετά το block1: (batch, 32, 20, 20)

        # ── Block 2: Μεσαίου εύρους patterns ─────────────────────────────────
        #
        # Το δεύτερο layer "βλέπει" ευρύτερα patterns συνδυάζοντας τις
        # 32 features του block1. Αυτό είναι η ιδέα της ιεραρχίας στα CNNs:
        #   Layer 1 → μαθαίνει απλά features (walls, robot positions)
        #   Layer 2 → μαθαίνει combinations (διάδρομος + crystal = "πήγαινε εκεί")
        #
        self.block2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        # Shape μετά το block2: (batch, 64, 20, 20)

        # ── Block 3: Downsampling (stride=2) ──────────────────────────────────
        #
        # Εδώ χρησιμοποιούμε stride=2: το φίλτρο μετακινείται 2 βήματα
        # αντί για 1. Αποτέλεσμα: ο spatial size μειώνεται στο μισό.
        #   20×20 → 10×10
        #
        # Γιατί κάνουμε downsampling;
        #   1. Μειώνει τον αριθμό παραμέτρων (λιγότερη μνήμη, γρηγορότερο)
        #   2. Αυξάνει το "receptive field" — κάθε feature "βλέπει"
        #      μεγαλύτερη περιοχή του αρχικού input
        #   3. Κάνει το δίκτυο πιο robust σε μικρές μετατοπίσεις
        #
        self.block3 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        # Shape μετά το block3: (batch, 64, 10, 10)

        # ── Block 4: Δεύτερο Downsampling ─────────────────────────────────────
        #
        # Άλλο ένα stride=2: 10×10 → 5×5
        # Τώρα κάθε "cell" στον output αντιστοιχεί σε μια 4×4 περιοχή
        # του αρχικού 20×20 grid (receptive field έχει μεγαλώσει πολύ).
        #
        self.block4 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        # Shape μετά το block4: (batch, 128, 5, 5)

        # ── Head: Flatten + Linear ─────────────────────────────────────────────
        #
        # Flatten: μετατρέπει τον 3D tensor (128, 5, 5) σε 1D vector.
        #   128 * 5 * 5 = 3200 τιμές
        #
        # Linear: fully-connected layer που συμπυκνώνει τα 3200 features
        # σε feature_dim (default: 256) τιμές.
        #
        # Αυτό το τελικό vector είναι η "κατανόηση" του CNN για την
        # κατάσταση του παιχνιδιού — η είσοδος για το επόμενο στάδιο
        # (LSTM ή απευθείας policy head).
        #
        self._flat_size = 128 * 5 * 5  # = 3200

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self._flat_size, feature_dim),
            nn.ReLU(),
        )
        # Shape τελικά: (batch, feature_dim)

        # ── Αρχικοποίηση βαρών (Weight Initialization) ────────────────────────
        #
        # Το πώς αρχικοποιούμε τα βάρη επηρεάζει το training.
        # He (Kaiming) initialization: σχεδιασμένο για ReLU activations.
        # Ιδέα: τα βάρη αρχικοποιούνται έτσι ώστε η διακύμανση του
        # signal να παραμένει σταθερή καθώς περνάει από layer σε layer.
        #
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: (batch, 14, 20, 20) → (batch, feature_dim)

        Args:
            x: observation tensor, shape (batch, 14, 20, 20)

        Returns:
            features: shape (batch, feature_dim)
        """
        x = self.block1(x)   # (batch, 32,  20, 20)
        x = self.block2(x)   # (batch, 64,  20, 20)
        x = self.block3(x)   # (batch, 64,  10, 10)
        x = self.block4(x)   # (batch, 128,  5,  5)
        x = self.head(x)     # (batch, feature_dim)
        return x

    def count_parameters(self) -> int:
        """Επιστρέφει τον συνολικό αριθμό εκπαιδεύσιμων παραμέτρων."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Παραλλαγές για τα comparison experiments ──────────────────────────────────
#
# Για να συγκρίνουμε αρχιτεκτονικές, ορίζουμε 3 εκδόσεις:
#   - Small:  λιγότερα filters, γρηγορότερο training
#   - Medium: η "κανονική" αρχιτεκτονική (default)
#   - Large:  περισσότερα filters, μεγαλύτερη capacity
#
# Αυτές θα χρησιμοποιηθούν στα config files για τα experiments.

class CNNEncoderSmall(nn.Module):
    """
    Μικρή παραλλαγή CNN: λιγότεροι filters.
    Channels: 14 → 16 → 32 → 32 → 64 → flatten → feature_dim
    Χρήσιμη ως baseline "απλό CNN".
    """

    def __init__(self, in_channels: int = 14, feature_dim: int = 256):
        super().__init__()
        self.feature_dim = feature_dim

        self.conv_layers = nn.Sequential(
            # Block 1: same size
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            # Block 2: same size
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            # Block 3: 20x20 → 10x10
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            # Block 4: 10x10 → 5x5
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 5 * 5, feature_dim),
            nn.ReLU(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.conv_layers(x))

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class CNNEncoderLarge(nn.Module):
    """
    Μεγάλη παραλλαγή CNN: περισσότεροι filters και ένα επιπλέον layer.
    Channels: 14 → 32 → 64 → 128 → 128 → 256 → flatten → feature_dim
    """

    def __init__(self, in_channels: int = 14, feature_dim: int = 256):
        super().__init__()
        self.feature_dim = feature_dim

        self.conv_layers = nn.Sequential(
            # Block 1: same size
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            # Block 2: same size
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            # Block 3: same size (extra layer για μεγαλύτερο receptive field)
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # Block 4: 20x20 → 10x10
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            # Block 5: 10x10 → 5x5
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )

        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256 * 5 * 5, feature_dim),
            nn.ReLU(),
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.head(self.conv_layers(x))

    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ── Registry: εύκολη επιλογή αρχιτεκτονικής από config ───────────────────────

ENCODER_REGISTRY = {
    "small":  CNNEncoderSmall,
    "medium": CNNEncoder,        # default
    "large":  CNNEncoderLarge,
}


def build_encoder(size: str = "medium", feature_dim: int = 256,
                  in_channels: int = 15) -> nn.Module:
    """
    Factory function: επιλέγει και δημιουργεί τον κατάλληλο encoder.

    Args:
        size:        "small" | "medium" | "large"
        feature_dim: μέγεθος output feature vector

    Returns:
        Ένα CNNEncoder* module έτοιμο για χρήση
    """
    if size not in ENCODER_REGISTRY:
        raise ValueError(f"Άγνωστο size '{size}'. Επιλογές: {list(ENCODER_REGISTRY)}")
    return ENCODER_REGISTRY[size](in_channels=in_channels, feature_dim=feature_dim)
