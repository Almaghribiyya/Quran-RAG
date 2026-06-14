"""
Why: File ini mengelola seluruh aturan kebijakan konteks (Context Policy Layer) untuk menyeleksi, menyaring, memprioritaskan, dan menyeimbangkan data chunk hasil retrieval.
Kegunaan & Manfaat: Menyediakan pemetaan pola proksi istilah sosial digital/modern (seperti judi online, pinjol, mental health) ke konsep Al-Qur'an, melakukan klasterisasi koherensi ayat menggunakan pembobotan interseksi token, serta menerapkan alokasi berimbang (Round-Robin) untuk query yang melibatkan banyak surah (multi-surah). File ini memastikan referensi ayat yang disajikan ke LLM dan pengguna akhir memiliki relevansi tematik yang tinggi serta distribusi data yang adil dan valid.

Referensi & Dependensi:
- Information Retrieval Evaluation & Coherence: https://qdrant.tech/articles/building-useful-search/
- Pydantic Response Schema Contract: `app.models.schemas.ReferensiItem`
- Query Intent Enum Definition: `app.services.query_intent.QueryIntent`
"""

import re
from dataclasses import dataclass

from app.models.schemas import ReferensiItem
from app.services.query_intent import QueryIntent, QueryIntentKind, normalize_query_text
from app.services.rag_history import should_use_history_for_query
from app.services.rag_references import (
    extract_allowed_history_reference_keys,
    normalize_reference_surah_key,
)
from app.services.surah_utils import resolve_total_ayat

# Daftar kata henti (stopwords) spesifik untuk penyaringan kata kunci saat proses klasterisasi referensi.
_REFERENCE_SELECTION_STOPWORDS = {
    "apa", "bagaimana","mengapa","kenapa","jelaskan","tolong","tentang","dalam","yang",
    "dan","atau","untuk","with","menurut","pada","itu","ini","al","quran","alquran","surah","surat","ayat","rujukan","referensi","kartu","hukum","tema","tafsir","kisah","ringkas","maksud","pandangan",
}

# Kamus proksi konversi teks angka manual berbahasa Indonesia menjadi tipe data integer numerik.
_NUMBER_WORDS = {
    "satu": 1,"dua": 2,"tiga": 3,"empat": 4,"lima": 5,
}

# Pola Ekspresi Reguler (RegEx) komprehensif untuk memetakan kata kunci pengguna (termasuk istilah modern) ke dalam topik Al-Qur'an.
_REFERENCE_TOPIC_PATTERNS: dict[str, str] = {
    # --- 1. RUKUN ISLAM & IBADAH MAHDHAH ---
    "salat": r"\b(salat|sholat|shalat|sembahyang|mendirikan salat|khusyuk|sujud|ruku)\b",
    "zakat": r"\b(zakat|sedekah|infaq|infak|menyucikan harta|zakat fitrah|zakat mal)\b",
    "puasa": r"\b(puasa|shaum|siyam|ramadan|ramadhan|berpuasa|menahan lapar)\b",
    "haji": r"\b(haji|umrah|umroh|makkah|mekkah|kakbah|thawaf|sa'i|wukuf|arafah|miqat)\b",
    "wudu": r"\b(wudu|wudhu|bersuci|mandi wajib|junub|hadas besar|hadas kecil)\b",
    "tayamum": r"\b(tayamum|debu|tanah yang suci|mengusap wajah dan tangan)\b",
    "doa": r"\b(doa|berdoa|memohon|meminta kepada allah|kabulkan|munajat)\b",
    "tobat": r"\b(tobat|taubat|ampunan|mengampuni|bertobat|istighfar|taubatan nasuha)\b",
    "qurban": r"\b(qurban|kurban|menyembelih|hewan ternak|udhiyah)\b",
    "kiblat": r"\b(kiblat|masjidil haram|arah salat|masjidil aqsa)\b",
    "azan": r"\b(azan|adzan|iqamah|panggilan salat|muazin|panggilan ibadah)\b",
    "masjid": r"\b(masjid|rumah allah|memakmurkan masjid|iktikaf|itikaf)\b",
    "baca_quran": r"\b(membaca al quran|tilawah|tartil|tajwid|tadarus|mushaf)\b",

    # --- 2. AKIDAH, IMAN & HAL GAIB ---
    "tauhid": r"\b(tauhid|esa|satu tuhan|tiada tuhan selain|mengesakan|tuhan semesta alam)\b",
    "syirik": r"\b(syirik|musyrik|menyekutukan|berhala|sesembahan|menyembah selain allah)\b",
    "munafik": r"\b(munafik|nifak|bermuka dua|pura pura beriman|dusta dalam hati)\b",
    "kafir": r"\b(kafir|ingkar|menolak kebenaran|tidak beriman|kufur)\b",
    "malaikat": r"\b(malaikat|jibril|mikail|izrail|israfil|pembawa wahyu|pencabut nyawa)\b",
    "nabi_rasul": r"\b(nabi|rasul|utusan|wahyu|kenabian|risalah)\b",
    "kitab_suci": r"\b(kitab suci|taurat|zabur|injil|al quran|suhuf)\b",
    "takdir": r"\b(takdir|ketetapan|qada|qadar|keputusan allah|lauhul mahfudz)\b",
    "jin_setan": r"\b(jin|setan|syaitan|iblis|qarin|bisikan setan|makhluk halus)\b",
    "sihir": r"\b(sihir|ilmu hitam|harut|marut|buhul|santet|pelet|guna guna)\b",

    # --- 3. KIAMAT & AKHIRAT (ESKATOLOGI) ---
    "kiamat": r"\b(kiamat|hari akhir|hari pembalasan|yaumul qiyamah|akhirat|hari kiamat)\b",
    "tanda_kiamat": r"\b(dajjal|yajuj|majuj|tiupan sangkakala|hari kehancuran|gunung berhamburan)\b",
    "alam_barzakh": r"\b(siksa kubur|azab kubur|alam barzakh|kehidupan setelah mati|pertanyaan kubur)\b",
    "yaumul_baats": r"\b(hari kebangkitan|dibangkitkan dari kubur|tulang belulang dihidupkan)\b",
    "yaumul_hisab": r"\b(hari perhitungan|hisab|menghitung amal|catatan amal|buku catatan)\b",
    "yaumul_mizan": r"\b(mizan|timbangan amal|timbangan kebaikan|timbangan keburukan)\b",
    "shirath": r"\b(shirath|jembatan|titian|melewati neraka|jembatan lurus)\b",
    "padang_mahsyar": r"\b(mahsyar|padang mahsyar|dikumpulkan di lapangan|hari berkumpul)\b",
    "surga": r"\b(surga|jannah|taman surga|sungai yang mengalir|pahala|bidadari|firdaus|naim)\b",
    "neraka": r"\b(neraka|jahannam|api neraka|siksa|azab|neraka wail|saqar|hawiyah)\b",

    # --- 4. HUKUM KELUARGA & PERNIKAHAN ---
    "nikah": r"\b(nikah|pernikahan|kawin|menikah|suami|istri|pasangan hidup|membangun rumah tangga)\b",
    "cerai": r"\b(cerai|talak|perceraian|berpisah|menjatuhkan talak)\b",
    "iddah": r"\b(iddah|masa tunggu|tiga kali suci|menunggu masa|wanita yang dicerai)\b",
    "mahar": r"\b(mahar|mas kawin|pemberian nikah|maskawin)\b",
    "poligami": r"\b(poligami|istri lebih dari satu|menikahi dua|menikahi tiga|menikahi empat)\b",
    "menyusui": r"\b(menyusui|susuan|anak susuan|ibu susu|menyapih|radha'ah)\b",
    "wali_nikah": r"\b(wali nikah|wali|persetujuan wali|menikahkan)\b",
    "anak_angkat": r"\b(anak angkat|adopsi|memanggil anak angkat)\b",
    "nusyuz": r"\b(nusyuz|istri membangkang|suami membangkang|meninggalkan ranjang)\b",
    "khulu": r"\b(khulu|istri menggugat cerai|gugat cerai|menebus diri)\b",
    "zina": r"\b(zina|pezina|selingkuh|perbuatan keji|mendekati zina|pelacur)\b",
    "homoseksual": r"\b(homoseksual|gay|lesbian|lgbt|menyukai sesama jenis|kaum luth|liwath)\b",

    # --- 5. MUAMALAH, EKONOMI & PIDANA ---
    "waris": r"\b(waris|warisan|harta peninggalan|wasiat|faraid|pembagian harta)\b",
    "hutang": r"\b(hutang|utang|pinjaman|mencatat utang|piutang|meminjamkan)\b",
    "riba": r"\b(riba|bunga|ribawi|tambahan pinjaman|melipatgandakan)\b",
    "dagang": r"\b(dagang|perdagangan|jual beli|berniaga|bisnis|timbangan|takaran)\b",
    "mencuri": r"\b(mencuri|pencuri|pencurian|curi|maling|memotong tangan)\b",
    "suap_korupsi": r"\b(suap|sogok|risywah|korupsi|memakan harta dengan batil|memakan harta negara)\b",
    "qisas": r"\b(qisas|hukum bunuh|balasan yang seimbang|nyawa dibalas nyawa)\b",
    "saksi": r"\b(saksi|kesaksian|menjadi saksi|persaksian)\b",
    "sumpah": r"\b(sumpah|janji|perjanjian|memenuhi janji|melanggar sumpah)\b",
    "saksi_palsu": r"\b(saksi palsu|kesaksian palsu|menyembunyikan kesaksian|berbohong dalam sidang)\b",
    "memerdekakan_budak": r"\b(memerdekakan budak|hamba sahaya|membebaskan budak)\b",

    # --- 6. MAKANAN, MINUMAN & PAKAIAN ---
    "makanan_halal": r"\b(makanan halal|thayyib|rezeki yang baik|makanan yang baik)\b",
    "makanan_haram": r"\b(makanan haram|bangkai|darah|daging babi|disembelih untuk berhala)\b",
    "khamr": r"\b(khamr|khamar|minuman keras|mabuk|alkohol|arak)\b",
    "judi": r"\b(judi|mengundi nasib|maysir|taruhan)\b",
    "aurat_jilbab": r"\b(aurat|jilbab|kerudung|menjulurkan jilbab|pakaian takwa|menundukkan pandangan)\b",
    "perhiasan": r"\b(perhiasan|berhias|emas|sutra|pakaian indah)\b",

    # --- 7. AKHLAK TERPUJI ---
    "orang_tua": r"\b(orang tua|kedua orang tua|ibu bapak|ayah ibu|walidain|ayah|ibu|birrul walidain)\b",
    "syukur": r"\b(syukur|bersyukur|berterima kasih|nikmat allah|alhamdulillah)\b",
    "sabar": r"\b(sabar|kesabaran|tabah|teguh|menahan diri|orang orang yang sabar)\b",
    "jujur": r"\b(jujur|benar|kebenaran|dapat dipercaya|tidak bohong|sidiq)\b",
    "ikhlas": r"\b(ikhlas|tulus|karena allah|memurnikan ketaatan)\b",
    "adil": r"\b(adil|keadilan|timbangan yang benar|tidak memihak|menetapkan hukum)\b",
    "maaf": r"\b(maaf|memaafkan|pemaaf|menahan amarah|berlapang dada)\b",
    "takwa": r"\b(takwa|taqwa|bertakwa|menjaga diri|takut kepada allah)\b",
    "tawakal": r"\b(tawakal|berserah diri|menyerahkan urusan kepada allah)\b",
    "amanah": r"\b(amanah|titipan|janji|menjaga kepercayaan|dapat dipercaya)\b",
    "kerja_keras": r"\b(kerja keras|bekerja|berusaha|ikhtiar|beramal|mencari rezeki)\b",
    "tawadhu": r"\b(tawadhu|rendah hati|tidak sombong|berjalan dengan rendah hati)\b",
    "husnuzzan": r"\b(husnuzzan|berprasangka baik|berpikir positif)\b",
    "silaturahmi": r"\b(silaturahmi|menyambung tali persaudaraan|kerabat|keluarga dekat)\b",
    "yatim_miskin": r"\b(yatim|piatu|miskin|fakir|menyantuni|anak panti)\b",

    # --- 8. AKHLAK TERCELA ---
    "durhaka_orang_tua": r"\b(durhaka|membangkang|membentak|menyakiti|ah kepada orang tua|melawan orang tua)\b",
    "sombong": r"\b(sombong|takabur|angkuh|membanggakan diri|merendahkan orang lain|ujub)\b",
    "dusta": r"\b(dusta|bohong|mendustakan|pembohong|kizib)\b",
    "gibah_fitnah": r"\b(gibah|menggunjing|fitnah|menuduh|berita bohong|memakan daging saudara|namimah)\b",
    "iri_dengki": r"\b(iri|dengki|hasad|cemburu|penyakit hati)\b",
    "marah": r"\b(marah|amarah|murka|emosi|pemarah|meledak ledak)\b",
    "pelit": r"\b(pelit|kikir|bakhil|menahan harta|kumed)\b",
    "boros": r"\b(boros|mubazir|menghamburkan harta|berlebih lebihan|hedon)\b",
    "zalim": r"\b(zalim|dzalim|aniaya|menganiaya|melampaui batas|sewenang wenang)\b",
    "putus_asa": r"\b(putus asa|jangan putus asa|berputus asa|hilang harapan)\b",
    "suuzzan": r"\b(suuzzan|prasangka buruk|mencari cari kesalahan|tajassus|curiga)\b",
    "riya": r"\b(riya|pamer|ingin dipuji|amal terhapus|sum'ah)\b",

    # --- 9. ISTILAH SOSIAL DIGITAL & MODERN (PROKSI KE AL-QURAN) ---
    "judi_online": r"\b(judi online|judol|slot|gacor|zeus|scatter|maxwin|taruhan|togel)\b",
    "pinjol_riba": r"\b(pinjol|paylater|pinjaman online|rentenir|bunga cicilan|kartu kredit|gestun)\b",
    "penipuan_online": r"\b(scam|phising|penipuan|investasi bodong|skema ponzi|nipu|penggelapan)\b",
    "mental_health": r"\b(mental health|depresi|anxiety|panic attack|kecemasan|stres berat|overthinking)\b",
    "insecure": r"\b(insecure|rendah diri|kurang percaya diri|tidak bersyukur dengan fisik|minder)\b",
    "burnout": r"\b(burnout|lelah mental|capek batin|stres kerja|hustle culture|gila kerja)\b",
    "childfree": r"\b(childfree|tidak mau punya anak|menolak keturunan)\b",
    "toxic_parenting": r"\b(toxic parent|strict parents|kekerasan pada anak|orang tua egois|pilih kasih)\b",
    "kdrt_abusive": r"\b(kdrt|abusive|kekerasan rumah tangga|memukul istri|suami kasar)\b",
    "pelakor_zina": r"\b(pelakor|pebinor|selingkuhan|merusak rumah tangga|perselingkuhan|kumpul kebo|fwb|open bo)\b",
    "hoax_cyberbullying": r"\b(hoaks|hoax|berita palsu|cyberbullying|hate speech|hujatan|netizen julid|body shaming)\b",
    "flexing": r"\b(flexing|crazy rich|pamer saldo|pamer harta|riya digital|pansos|caper)\b",
    "lgbt_modern": r"\b(lgbt|pride|transgender|ganti kelamin|operasi kelamin|gay|lesbi|banci|tomboy)\b",

    # --- 10. KEHIDUPAN & FENOMENA ALAM ---
    "penciptaan_manusia": r"\b(tanah liat|nutfah|segumpal darah|tulang belulang|ditiupkan roh|air mani|rahim)\b",
    "alam_semesta": r"\b(tujuh langit|penciptaan langit|bintang bintang|tata surya|peredaran bulan|matahari)\b",
    "siang_malam": r"\b(siang dan malam|pergantian malam|fajar|waktu senja|gelap gulita)\b",
    "lautan": r"\b(lautan|bahtera|ombak|mutiara|dua laut mengalir|laut terbelah|kapal)\b",
    "gunung_bumi": r"\b(gunung|pasak bumi|gempa|bumi dihamparkan|tumbuh tumbuhan|hujan)\b",
    "hewan": r"\b(lebah|madu|semut|laba laba|burung|unta|sapi|kuda|nyamuk|lalat|keledai)\b",
}


def query_requests_verse_reference(normalized_query: str) -> bool:
    """
    Mendeteksi apakah pengguna secara eksplisit meminta ayat atau dalil rujukan teks Al-Qur'an.
    Tujuan: Menentukan klasifikasi perilaku hilir untuk menampilkan atau menyembunyikan penanda kartu ayat rujukan.
    """
    return bool(
        re.search(
            r"\b(ayat|rujukan|referensi|dalil|surah\s+berapa|surat\s+berapa|teks\s+arab)\b",
            normalized_query,
        )
    )


def extract_requested_reference_count(normalized_query: str) -> int | None:
    """
    Mengekstraksi jumlah nominal spesifik ayat rujukan yang diminta pengguna dalam string query (baik numerik maupun teks kata bilangan).
    Tujuan: Memberikan fleksibilitas pada sistem untuk membatasi jumlah keluaran kartu ayat sesuai permintaan tekstual user (maksimal 5).
    """
    if not normalized_query:
        return None
    match = re.search(
        r"\b(\d{1,2})\s+(?:ayat|rujukan|referensi|kartu)\b",
        normalized_query,
    )
    if match:
        return max(1, min(int(match.group(1)), 5))
    for word, value in _NUMBER_WORDS.items():
        if re.search(rf"\b{word}\s+(?:ayat|rujukan|referensi|kartu)\b", normalized_query):
            return value
    return None


def resolve_top_k(intent: QueryIntent, requested_top_k: int) -> int:
    """
    Menghitung batas nilai top_k dinamis untuk retrieval dokumen berdasarkan intent kueri yang terdeteksi.
    Tujuan: Mengoptimalkan efisiensi token window dengan memperluas top_k pada pencarian lingkup luas (seperti tafsir surah penuh) atau mempersempitnya pada kueri identitas sistem.
    """
    safe_top_k = max(1, min(requested_top_k, 5))
    if intent.explicit_ayat_range:
        return max(safe_top_k, min(len(intent.explicit_ayat_range), 5))
    if intent.kind in {QueryIntentKind.ASK_SYSTEM_IDENTITY, QueryIntentKind.ASK_AYAT_SPESIFIK}:
        return 1
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        if intent.explicit_surah and not intent.explicit_ayat_range and len(intent.explicit_surahs) <= 1:
            total_ayat = resolve_total_ayat(intent.explicit_surah)
            if total_ayat is not None and total_ayat <= 10:
                return max(safe_top_k, total_ayat)
        if len(intent.explicit_surahs) >= 2:
            return max(safe_top_k, 8 if intent.full_scope_requested else 4)
        return max(safe_top_k, 3)
    if intent.kind in {
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }:
        return max(safe_top_k, 3)
    return min(safe_top_k, 3)


def resolve_user_reference_limit(intent: QueryIntent, pertanyaan: str) -> int:
    """
    Menetapkan batas final jumlah kartu rujukan ayat yang diizinkan untuk dikembalikan ke sisi pengguna (UI response boundary).
    Tujuan: Menjamin penyembunyikan rujukan (return 0) pada jenis kueri ringkasan obrolan serta kueri metadata yang tidak membutuhkan lampiran ayat.
    """
    normalized = normalize_query_text(pertanyaan)
    requests_refs = query_requests_verse_reference(normalized)
    requested_count = extract_requested_reference_count(normalized)
    if intent.kind in {QueryIntentKind.ASK_CONVERSATION_SUMMARY, QueryIntentKind.ASK_SYSTEM_IDENTITY}:
        return 0
    if intent.explicit_ayat_range:
        return min(len(intent.explicit_ayat_range), 5)

    metadata_intents = {
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }
    if intent.kind in metadata_intents and not query_requests_verse_reference(normalized):
        return 0
    if requested_count is not None:
        return requested_count
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return 1
    if intent.kind == QueryIntentKind.ASK_TEMA:
        return 3
    if intent.kind == QueryIntentKind.ASK_KISAH:
        return 3
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        return 3
    return 1 if requests_refs else 0


def _tokenize_reference_selection_text(text: str) -> set[str]:
    """
    Memecah teks rujukan menjadi kumpulan token kata unik berukuran minimal 3 karakter dengan eliminasi kata henti (stopwords).
    Tujuan: Menyiapkan representasi korpus kata bersih untuk kalkulasi interseksi kemiripan leksikal teks.
    """
    normalized = normalize_query_text(text or "")
    if not normalized:
        return set()
    tokens = set(re.findall(r"[a-z0-9']{3,}", normalized))
    return {token for token in tokens if token not in _REFERENCE_SELECTION_STOPWORDS}


def _reference_selection_text(ref: ReferensiItem) -> str:
    """
    Menggabungkan seluruh field tekstual dari objek rujukan (nama surah, terjemahan, tafsir wajiz/tahlili, catatan kaki) menjadi satu string tunggal.
    Tujuan: Menyediakan korpus teks gabungan yang utuh untuk dianalisis kecocokan polanya terhadap kueri dasar.
    """
    return " ".join(
        part
        for part in (
            ref.surah,
            ref.terjemahan,
            ref.tafsir_wajiz,
            ref.tafsir_tahlili[:240] if ref.tafsir_tahlili else "",
            ref.catatan_kaki,
        )
        if part
    )


def _reference_topic_patterns_for_query(normalized_query: str) -> list[str]:
    """
    Memilih daftar ekspresi reguler topik utama yang cocok berdasarkan analisis awal kata kunci kueri mentah.
    Tujuan: Mempercepat kalkulasi pencocokan pola tematik krusial (seperti kasus sensitif: riba, pencurian, hubungan orang tua-anak) pada tahap pemeringkatan klaster.
    """
    patterns: list[str] = []
    query = normalized_query or ""
    if re.search(r"\briba\b", query):
        patterns.append(_REFERENCE_TOPIC_PATTERNS["riba"])
    if re.search(r"\b(mencuri|pencuri|curi|maling)\b", query):
        patterns.append(_REFERENCE_TOPIC_PATTERNS["mencuri"])
    if re.search(r"\b(orang tua|ayah|ibu|walidain|kedua orang tua)\b", query):
        patterns.append(_REFERENCE_TOPIC_PATTERNS["orang_tua"])
    if (
        re.search(r"\b(orang tua|ayah|ibu|walidain|kedua orang tua)\b", query)
        and re.search(r"\b(durhaka|membangkang|membentak|menyakiti|ah)\b", query)
    ):
        patterns.append(_REFERENCE_TOPIC_PATTERNS["durhaka_orang_tua"])
    return patterns


def _select_coherent_reference_cluster(
    pertanyaan: str,
    referensi: list[ReferensiItem],
    ref_limit: int,
) -> list[ReferensiItem]:
    """
    Menyeleksi sekumpulan item rujukan yang paling koheren secara leksikal dan tematik terhadap kueri pengguna serta item rujukan utama (lead item).
    Tujuan: Mencegah terpilihnya rujukan melompat (outliers) dengan menerapkan skema skoring gabungan berbasis tuple-ranking (jumlah hit pola, irisan kueri, irisan lead, kesamaan surah, skor dense).
    """
    if not referensi or ref_limit <= 0:
        return []
    if len(referensi) <= ref_limit:
        return referensi[:ref_limit]

    query_tokens = _tokenize_reference_selection_text(pertanyaan)
    query_patterns = _reference_topic_patterns_for_query(normalize_query_text(pertanyaan))
    lead = referensi[0]
    lead_tokens = _tokenize_reference_selection_text(_reference_selection_text(lead))

    scored: list[tuple[tuple[float, float, float, float, float], ReferensiItem]] = []
    for idx, ref in enumerate(referensi):
        ref_text = _reference_selection_text(ref)
        ref_tokens = _tokenize_reference_selection_text(ref_text)
        query_overlap = len(ref_tokens & query_tokens)
        lead_overlap = len(ref_tokens & lead_tokens)
        pattern_hits = sum(
            1 for pattern in query_patterns if re.search(pattern, ref_text, flags=re.IGNORECASE)
        )
        same_surah = 1.0 if ref.surah == lead.surah else 0.0
        score = float(ref.skor_kemiripan or 0.0)
        
        # Penyusunan metrik peringkat multi-kriteria untuk pengurutan komparatif yang deterministik
        rank = (
            (pattern_hits * 2) + query_overlap + lead_overlap + same_surah,
            pattern_hits,
            query_overlap,
            same_surah,
            score - (idx * 0.0001)  # Mengurangi nilai sangat kecil sebagai penalti berbasis urutan ranking retrieval asli
        )
        scored.append((rank, ref))

    scored.sort(key=lambda item: item[0], reverse=True)
    selected: list[ReferensiItem] = []
    seen: set[str] = set()
    for _, ref in scored:
        key = f"{normalize_reference_surah_key(ref.surah)}:{ref.ayat}"
        if key in seen:
            continue
        selected.append(ref)
        seen.add(key)
        if len(selected) >= ref_limit:
            break
    return selected[:ref_limit]


def select_user_references(
    intent: QueryIntent,
    pertanyaan: str,
    referensi: list[ReferensiItem],
) -> list[ReferensiItem]:
    """
    Fungsi utama eksternal untuk menyaring daftar referensi ayat rujukan pengguna sesuai batasan kuota limitasi sistem.
    Tujuan: Menjalankan algoritma pengklasteran koheren (coherent clustering) secara selektif hanya untuk pencarian jenis tematik, kisah, dan tafsir surah.
    """
    if not referensi:
        return []
    ref_limit = resolve_user_reference_limit(intent, pertanyaan)
    if ref_limit <= 0:
        return []
    if intent.kind in {
        QueryIntentKind.ASK_TEMA,
        QueryIntentKind.ASK_KISAH,
        QueryIntentKind.ASK_TAFSIR_SURAH,
    }:
        return _select_coherent_reference_cluster(pertanyaan, referensi, ref_limit)
    return referensi[:ref_limit]


def build_reference_signature(referensi: list[ReferensiItem]) -> str:
    """
    Membuat string penanda (signature key) unik gabungan dari pasangan nama_surah:nomor_ayat dipisahkan karakter pipa (|).
    Tujuan: Menyediakan hash representasi ringkas dari seluruh koleksi referensi aktif untuk keperluan audit jejak pencarian atau caching.
    """
    return "|".join(f"{r.surah}:{r.ayat}" for r in referensi)


def prioritize_history_references_for_followup(chunks, intent: QueryIntent, riwayat_percakapan):
    """
    Mengevaluasi dan menata ulang urutan data chunk hasil retrieval untuk memprioritaskan dokumen yang pernah dibahas pada giliran obrolan sebelumnya (history-aware context alignment).
    Tujuan: Mempertahankan fokus konteks perbincangan multi-turn (follow-up query) agar jawaban LLM tetap berkesinambungan dan konsisten.
    """
    if not chunks or not riwayat_percakapan:
        return chunks
    if intent.explicit_surah or intent.explicit_ayat is not None:
        return chunks
    if not should_use_history_for_query(intent.normalized_query):
        return chunks

    allowed_keys = extract_allowed_history_reference_keys(riwayat_percakapan)
    if not allowed_keys:
        return chunks
    prioritized = [
        chunk for chunk in chunks
        if f"{normalize_reference_surah_key(chunk.nama_surah)}:{chunk.ayat}" in allowed_keys
    ]
    return prioritized or chunks


def deduplicate_chunks(raw_chunks):
    """
    Menghilangkan duplikasi data chunk yang memiliki nomor surah dan nomor ayat yang sama persis (deduplication filter).
    Tujuan: Menjamin integritas data agar tidak ada ayat kembar yang masuk berulang kali ke jendela konteks prompt LLM akibat variasi query expansion.
    """
    seen = set()
    unique = []
    for chunk in raw_chunks:
        key = f"{chunk.surah}-{chunk.ayat}"
        if key not in seen:
            seen.add(key)
            unique.append(chunk)
    return unique


def filter_chunks_by_intent(chunks, intent: QueryIntent):
    """
    Melakukan penyaringan (hard-filtering) koleksi chunk berdasarkan batasan surah, rentang ayat, atau nomor ayat tunggal yang didefinisikan secara eksplisit oleh pengguna.
    Tujuan: Mengisolasi korpus data rujukan agar bersih dari ayat luar batas yang lolos dari pencarian semantik bebas.
    """
    filtered = chunks
    if intent.explicit_surah:
        allowed_surahs = set(intent.explicit_surahs or [intent.explicit_surah])
        filtered = [c for c in filtered if c.nama_surah in allowed_surahs]
    if intent.explicit_ayat_range:
        allowed_ayat = set(intent.explicit_ayat_range)
        filtered = [c for c in filtered if c.ayat in allowed_ayat]
    if intent.explicit_ayat is not None:
        filtered = [c for c in filtered if c.ayat == intent.explicit_ayat]
    return filtered


def balance_multi_surah_chunks(chunks, intent: QueryIntent, top_k: int):
    """
    Menyeimbangkan porsi sebaran data chunk dari berbagai surah menggunakan skema penggabungan berputar (Round-Robin Allocation).
    Tujuan: Mencegah dominasi satu surah tertentu (yang kebetulan memiliki skor densitas tinggi) pada query perbandingan multi-surah, sehingga representasi data tetap berimbang dari masing-masing pihak surah.
    """
    if len(intent.explicit_surahs) < 2:
        return chunks[:top_k]

    # Mengelompokkan chunk ke dalam wadah (bucket) terpisah berdasarkan nama surah masing-masing
    grouped = {name: [] for name in intent.explicit_surahs}
    for chunk in chunks:
        if chunk.nama_surah in grouped:
            grouped[chunk.nama_surah].append(chunk)
    for bucket in grouped.values():
        bucket.sort(key=lambda item: item.score, reverse=True)

    selected = []
    used = set()
    max_rounds = max((len(bucket) for bucket in grouped.values()), default=0)
    
    # Pendistribusian berputar (interleaving) chunk dari tiap wadah surah secara bergantian
    for idx in range(max_rounds):
        if len(selected) >= top_k:
            break
        for surah_name in intent.explicit_surahs:
            if len(selected) >= top_k:
                break
            bucket = grouped.get(surah_name, [])
            if idx >= len(bucket):
                continue
            candidate = bucket[idx]
            key = f"{candidate.nama_surah}:{candidate.ayat}"
            if key not in used:
                used.add(key)
                selected.append(candidate)

    # Mengambil sisa kandidat cadangan dari daftar asli jika kuota top_k belum terpenuhi sepenuhnya
    if len(selected) < top_k:
        remaining = [chunk for chunk in chunks if f"{chunk.nama_surah}:{chunk.ayat}" not in used]
        remaining.sort(key=lambda item: item.score, reverse=True)
        for chunk in remaining:
            if len(selected) >= top_k:
                break
            selected.append(chunk)
    return selected[:top_k]


def detect_answer_mode(intent: QueryIntent, pertanyaan: str) -> str:
    """
    Mengklasifikasikan mode format jawaban (answer generation token mode) yang paling relevan untuk diolah oleh sistem pembuatan prompt hilir.
    Tujuan: Mengatur struktur pembungkus luaran respons (misalnya dialihkan ke mode metadata khusus, rangkuman, multi-surah, tafsir mendalam, atau tematik standar).
    """
    normalized = normalize_query_text(pertanyaan)
    if intent.kind == QueryIntentKind.ASK_CONVERSATION_SUMMARY:
        return "conversation_summary"
    if intent.kind == QueryIntentKind.ASK_SYSTEM_IDENTITY:
        return "identity"
    if intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH and len(intent.explicit_surahs) >= 2:
        return "multi_surah"
    if intent.kind in {
        QueryIntentKind.ASK_SURAH_METADATA,
        QueryIntentKind.ASK_ENTITY_ALIAS,
        QueryIntentKind.ASK_QURAN_METADATA,
    }:
        return "metadata"
    if "tafsir" in normalized or intent.kind == QueryIntentKind.ASK_TAFSIR_SURAH:
        return "tafsir"
    if intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
        return "ayat"
    return "tematik"


def _to_unit_interval(score: float) -> float:
    """Mengunci nilai skor numerik agar selalu berada dalam interval matematika tertutup standar kemiripan [0.0, 1.0]."""
    return max(0.0, min(1.0, float(score)))


def _safe_int(value, default: int = 0) -> int:
    """Melakukan casting objek input menjadi tipe data integer secara aman guna menangani fatal error ValueError runtime."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def build_referensi(chunks) -> list[ReferensiItem]:
    """
    Mentransformasikan kumpulan objek chunk data internal hasil seleksi akhir ke dalam bentuk daftar skema kontrak respons ReferensiItem.
    Tujuan: Menstandardisasi output data (termasuk pembulatan skor cosine 4 digit di belakang koma) agar siap dikonsumsi secara konsisten oleh layer API / client frontend.
    """
    return [
        ReferensiItem(
            # Tampilkan skor semantic (dense) asli dari retrieval.
            skor_kemiripan=round(_to_unit_interval(getattr(c, "dense_score", c.score)), 4),
            surah=c.nama_surah,
            nomor_surah=_safe_int(getattr(c, "surah", 0), 0),
            ayat=_safe_int(getattr(c, "ayat", 0), 0),
            juz=_safe_int(getattr(c, "juz", 0), 0),
            halaman=_safe_int(getattr(c, "halaman", 0), 0),
            teks_arab=c.teks_arab,
            terjemahan=c.terjemahan,
            transliterasi=c.transliterasi,
            tafsir_wajiz=c.tafsir_wajiz,
            tafsir_tahlili=c.tafsir_tahlili,
            kategori_surah=getattr(c, "kategori_surah", ""),
            arti_surah=getattr(c, "arti_surah", ""),
            catatan_kaki=getattr(c, "catatan_kaki", ""),
        )
        for c in chunks
    ]