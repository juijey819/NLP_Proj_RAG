"""IDX-IC sector & business-model routing profiles for the 41 audited issuers."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class IssuerProfile:
    ticker: str
    idx_sector: str
    business_group: str
    peer_group: str
    accounting_regime: str = "psak_general"
    comparability_notes: tuple[str, ...] = field(default_factory=tuple)


ISSUER_PROFILES: dict[str, IssuerProfile] = {
    # --- Perbankan Konvensional ---
    "BBCA": IssuerProfile("BBCA", "Keuangan", "bank_conventional", "banks_conventional", "psak_bank"),
    "BBRI": IssuerProfile(
        "BBRI",
        "Keuangan",
        "bank_conventional",
        "banks_conventional",
        "psak_bank",
        ("Dominasi segmen kredit mikro memengaruhi NIM dan beban pencadangan vs bank korporasi.",),
    ),
    "BMRI": IssuerProfile("BMRI", "Keuangan", "bank_conventional", "banks_conventional", "psak_bank"),
    "BBNI": IssuerProfile("BBNI", "Keuangan", "bank_conventional", "banks_conventional", "psak_bank"),
    "BBTN": IssuerProfile(
        "BBTN",
        "Keuangan",
        "bank_conventional",
        "banks_conventional",
        "psak_bank",
        ("Konsentrasi tinggi pada kredit pemilikan rumah (KPR/subsidi) memengaruhi LDR dan struktur biaya dana.",),
    ),
    # --- Perbankan Syariah ---
    "BRIS": IssuerProfile("BRIS", "Keuangan", "bank_sharia", "banks_sharia", "psak_sharia"),
    "BTPS": IssuerProfile(
        "BTPS",
        "Keuangan",
        "bank_sharia",
        "banks_sharia",
        "psak_sharia",
        ("Fokus pembiayaan syariah mikro menghasilkan NIM/imbal hasil tinggi namun profil risiko berbeda dari BRIS.",),
    ),
    # --- Properti & Real Estat ---
    "BSDE": IssuerProfile("BSDE", "Properti & Real Estat", "property_developer", "property_developers"),
    "CTRA": IssuerProfile("CTRA", "Properti & Real Estat", "property_developer", "property_developers"),
    "PWON": IssuerProfile(
        "PWON",
        "Properti & Real Estat",
        "property_developer",
        "property_developers",
        comparability_notes=("Porsi pendapatan berulang (mal/hotel/perkantoran) tinggi dibanding pengembang residensial murni.",),
    ),
    "SMRA": IssuerProfile("SMRA", "Properti & Real Estat", "property_developer", "property_developers"),
    # --- Barang Konsumen Primer ---
    "ICBP": IssuerProfile("ICBP", "Barang Konsumen Primer", "consumer_fmcg", "fmcg_packaged_food"),
    "INDF": IssuerProfile(
        "INDF",
        "Barang Konsumen Primer",
        "consumer_fmcg",
        "fmcg_packaged_food",
        comparability_notes=("Perusahaan induk dari ICBP plus agribisnis/tepung terigu; hindari agregasi ganda dengan ICBP.",),
    ),
    "MYOR": IssuerProfile("MYOR", "Barang Konsumen Primer", "consumer_fmcg", "fmcg_packaged_food"),
    "UNVR": IssuerProfile("UNVR", "Barang Konsumen Primer", "consumer_fmcg", "fmcg_packaged_food"),
    "AMRT": IssuerProfile("AMRT", "Barang Konsumen Primer", "retail_minimarket", "retail_minimarket"),
    "MIDI": IssuerProfile(
        "MIDI",
        "Barang Konsumen Primer",
        "retail_minimarket",
        "retail_minimarket",
        comparability_notes=("Anak usaha/afiliasi terhubung dengan grup AMRT.",),
    ),
    # --- Barang Konsumen Non-Primer ---
    "ACES": IssuerProfile(
        "ACES",
        "Barang Konsumen Non-Primer",
        "retail_discretionary",
        "retail_specialty",
        comparability_notes=("Penghentian lisensi ACE pada 31 Des 2024 dan transisi merek AZKO mulai 2025 memengaruhi tren 2025+.",),
    ),
    "MAPI": IssuerProfile("MAPI", "Barang Konsumen Non-Primer", "retail_discretionary", "retail_specialty"),
    "AUTO": IssuerProfile("AUTO", "Barang Konsumen Non-Primer", "automotive_parts", "automotive_group"),
    # --- Infrastruktur (Telco & Menara) ---
    "TLKM": IssuerProfile(
        "TLKM",
        "Infrastruktur",
        "telco_operator",
        "telco_operators",
        comparability_notes=("Grup terintegrasi (seluler Telkomsel, fixed broadband, menara Mitratel/MTEL).",),
    ),
    "EXCL": IssuerProfile(
        "EXCL",
        "Infrastruktur",
        "telco_operator",
        "telco_operators",
        comparability_notes=("Merger efektif 16 April 2025; seluruh snapshot 2023-2025 Q1 adalah XL Axiata pramerger.",),
    ),
    "MTEL": IssuerProfile("MTEL", "Infrastruktur", "tower_infra", "telco_towers"),
    "TBIG": IssuerProfile("TBIG", "Infrastruktur", "tower_infra", "telco_towers"),
    "TOWR": IssuerProfile("TOWR", "Infrastruktur", "tower_infra", "telco_towers"),
    # --- Kesehatan ---
    "HEAL": IssuerProfile("HEAL", "Kesehatan", "healthcare_hospital", "healthcare_hospitals"),
    "MIKA": IssuerProfile("MIKA", "Kesehatan", "healthcare_hospital", "healthcare_hospitals"),
    "SILO": IssuerProfile("SILO", "Kesehatan", "healthcare_hospital", "healthcare_hospitals"),
    "KLBF": IssuerProfile("KLBF", "Kesehatan", "healthcare_pharma", "healthcare_pharma"),
    "SIDO": IssuerProfile("SIDO", "Kesehatan", "healthcare_pharma", "healthcare_pharma"),
    # --- Energi (Batu Bara) ---
    "ADRO": IssuerProfile(
        "ADRO",
        "Energi",
        "coal_mining",
        "mining_coal",
        comparability_notes=("Dekonsolidasi bisnis batu bara termal (AADI) akhir 2024 & perubahan nama menjadi Alamtri memengaruhi perbandingan 2024–2025.",),
    ),
    "GEMS": IssuerProfile("GEMS", "Energi", "coal_mining", "mining_coal"),
    "ITMG": IssuerProfile("ITMG", "Energi", "coal_mining", "mining_coal"),
    # --- Barang Baku (Logam) ---
    "AMMN": IssuerProfile("AMMN", "Barang Baku", "metals_mining", "mining_metals"),
    "ANTM": IssuerProfile("ANTM", "Barang Baku", "metals_mining", "mining_metals"),
    "INCO": IssuerProfile("INCO", "Barang Baku", "metals_mining", "mining_metals"),
    "MDKA": IssuerProfile("MDKA", "Barang Baku", "metals_mining", "mining_metals"),
    # --- Teknologi ---
    "GOTO": IssuerProfile(
        "GOTO",
        "Teknologi",
        "tech_platform",
        "tech_platforms",
        comparability_notes=("Dekonsolidasi Tokopedia efektif 1 Feb 2024 membuat pendapatan dan beban 2024–2025 tidak sebanding langsung dengan 2023.",),
    ),
    "BUKA": IssuerProfile("BUKA", "Teknologi", "tech_platform", "tech_platforms"),
    # --- Perindustrian ---
    "ASII": IssuerProfile(
        "ASII",
        "Perindustrian",
        "industrial_conglomerate",
        "industrial_conglomerates",
        comparability_notes=("Konglomerasi multisektor (otomotif, jasa keuangan, alat berat/UNTR, agribisnis).",),
    ),
    "UNTR": IssuerProfile(
        "UNTR",
        "Perindustrian",
        "industrial_conglomerate",
        "industrial_conglomerates",
        comparability_notes=("Anak usaha ASII di segmen alat berat, kontraktor pertambangan, dan tambang.",),
    ),
}


def get_issuer_profile(ticker: str, fallback_sector: str = "") -> IssuerProfile:
    """Resolve business-model and peer-group routing for an IDX ticker."""
    key = ticker.strip().upper()
    if key in ISSUER_PROFILES:
        return ISSUER_PROFILES[key]
    return IssuerProfile(
        ticker=key,
        idx_sector=fallback_sector or "Unknown",
        business_group="nonfin_general",
        peer_group="general",
    )


def get_peer_tickers(ticker: str) -> list[str]:
    """Return peer tickers sharing the same business-model peer group."""
    profile = get_issuer_profile(ticker)
    return sorted(t for t, p in ISSUER_PROFILES.items() if p.peer_group == profile.peer_group)
