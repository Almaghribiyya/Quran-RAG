"""
Why: File ini berfungsi sebagai koordinator khusus untuk fase "Retrieval" (pengambilan dokumen). Memisahkan logika pencarian yang kompleks (escalation, query rewriting, quality gate) dari RAGService.
Kegunaan & Manfaat: Membuat sistem pengambilan ayat lebih cerdas dan tahan banting (resilient) dengan mencoba berbagai strategi (fuzzy search, exact match) ketika hasil pencarian awal kurang memuaskan, guna meminimalkan false-negative.

Referensi & Dependensi:
- Qdrant Search API: https://qdrant.tech/documentation/concepts/search/
"""

import logging
import re
from dataclasses import dataclass

from app.services import rag_helpers as helpers
from app.services.embedding_service import EmbeddingService, RetrievedChunk
from app.services.llm_service import LLMService
from app.services.query_intent import QueryIntent, QueryIntentKind

logger = logging.getLogger(__name__)

# Daftar kata henti fokus (focus stopwords) yang komprehensif untuk menyaring noise bahasa chatbot non-semantik.
_FOCUS_TOKEN_STOPWORDS = {
    "apa", "siapa", "bagaimana", "mengapa", "kenapa", "jelaskan", "tolong", 
    "dalam", "tentang", "yang", "dan", "atau", "untuk", "dengan", "menurut", 
    "pada", "itu", "ini", "al", "quran", "alquran", "surah", "surat", "ayat", 
    "hukum", "tafsir", "tema", "kisah", "perilaku", "kepada", "terhadap", 
    "memandang", "adalah", "apakah", "bagaimanakah", "dimana", "siapakah", 
    "berapakah", "sebutkan", "carikan", "berikan", "arti", "makna", "kandungan",

    # Preposisi & Kata Sambung
    "dari", "ke", "di", "hal", "tersebut", "nya", "serta", "supaya", "agar", 
    "karena", "sebab", "akibat", "jadi", "lalu", "kemudian", "seperti", "macam", "jenis",
    
    # Kata Partikel & Gaul Informal (User sering pakai ini di chatbot)
    "kah", "lah", "sih", "dong", "nah", "ya", "yuk", "mari", "coba",
    
    # Kata Kerja Pengantar (Tidak memiliki nilai semantik ayat)
    "mencari", "melihat", "membaca", "menceritakan", "membahas", "berbunyi", 
    "mengatakan", "menyebutkan", "disebutkan", "menjelaskan", "dijelaskan",
    "cari", "temukan", "tunjukkan", "perlihatkan", "bantu", "kasih", "tahu", "beritahu",
    "uraikan", "rincikan", "sebut",
    
    # Kata Sifat & Modalitas Tambahan
    "bisa", "dapat", "boleh", "harus", "wajib", "adakah", "benarkah", 
    "bolehkah", "bisakah", "haruskah", "wajarkah",
    
    # Rujukan & Noun Teks
    "maksud", "maksudnya", "tujuan", "tujuannya", "dalil", "dasar", "rujukan", 
    "referensi", "sumber", "ayatnya", "surahnya", "suratnya", "teks", "bacaan", 
    "lafaz", "arab", "terjemah", "terjemahannya", "tafsirnya", "maknanya", "artinya",

    # KATA GANTI ORANG (Pronoun)
    "saya", "aku", "kita", "kami", "kamu", "anda", "kalian", "mereka", "dia", "beliau",
    
    # KETERANGAN WAKTU & KEADAAN
    "kapan", "sekarang", "besok", "kemarin", "hari", "waktu", "saat", "ketika", "pas", 
    "pernah", "belum", "sudah", "lagi", "sedang", "akan", 
    
    # KATA KERJA INTENSI / OPERASIONAL
    "mau", "ingin", "pengen", "minta", "tolongin", "cobain", "liatin", "tunjukin", 
    "bacain", "tuliskan", "sebutin", "jelaskanlah", "artikan", "terjemahkan", "carik", 
    "bantuin", "kasihkan", "dapetin",
    
    # KATA PARTIKEL, SAMBUNG & BAHASA CHAT (Filler words)
    "kan", "kok", "yah", "lho", "yaudah", "oke", "emang", "emangnya", "buat", "bagi", 
    "oleh", "pun", "cuma", "hanya", "saja", "tuh", "nih",

    # SALAM & BASA-BASI AI
    "assalamualaikum", "waalaikumsalam", "bismillah", "alhamdulillah", "astaghfirullah",
    "subhanallah", "masyaallah", "insyaallah", "permisi", "maaf", "punten", "makasih",
    "thanks", "min", "bot", "ai", "chat", "gpt", "gemini", "halo", "hai",

    # KATA GANTI & PARTIKEL TAMBAHAN
    "dong", "deh", "kek", "kayak", "kayaknya", "sepertinya", "mungkin", "barangkali",
    "emangnya", "nyari", "yaitu", "yakni", "ialah", "merupakan", "aja", "belaka",

    # KATA KETERANGAN DERAJAT & PERBANDINGAN
    "sangat", "paling", "lebih", "kurang", "agak", "terlalu", "cukup", "lumayan",
    "mending", "daripada", "sebaiknya", "seharusnya",

    # TRANSISI & URUTAN
    "terus", "habis", "setelah", "sebelum", "selama", "lalu", "kemudian", "selanjutnya",
    "btw", "fyi", "oiya", "oh", "hmm", "eh", "wah", "masa",

    # SINGKATAN LAINNYA
    "dsb", "dll", "dst", "dkk", "tuh", "deh", "loh", "toh"
}

# Pola RegEx pemetaan fokus semantik (proksi kueri modern dan istilah fikih) untuk validasi silang teks ayat.
_SEMANTIC_FOCUS_PATTERNS: dict[str, str] = {
    "riba": r"\b(riba|bunga|ribawi)\b",
    "mencuri": r"\b(mencuri|pencuri|pencurian|curi|maling|potong)\b",
    "orang_tua": r"\b(orang tua|kedua orang tua|ibu bapak|ayah ibu|walidain|ayah|ibu)\b",
    "durhaka_orang_tua": r"\b(durhaka|membangkang|membentak|menyakiti|ah kepada orang tua|berbakti|berbuat baik|lemah lembut)\b",
    "puasa": r"\b(puasa|shaum|siyam|ramadan|ramadhan|berpuasa)\b",
    "kiamat": r"\b(kiamat|hari akhir|hari pembalasan|yaumul qiyamah|akhirat)\b",
    "waris": r"\b(waris|warisan|harta peninggalan|wasiat|faraid)\b",
    "nikah": r"\b(nikah|pernikahan|kawin|menikah|suami|istri)\b",
    "zina": r"\b(zina|pezina|selingkuh|perbuatan keji)\b",

    # IBADAH & RUKUN ISLAM
    "salat": r"\b(salat|sholat|shalat|sembahyang|mendirikan salat)\b",
    "zakat": r"\b(zakat|sedekah|infaq|infak|menyucikan harta)\b",
    "haji": r"\b(haji|umrah|umroh|makkah|mekkah|kakbah|thawaf)\b",
    "wudu": r"\b(wudu|wudhu|bersuci|mandi wajib|junub)\b",
    "tayamum": r"\b(tayamum|debu|tanah yang suci)\b",
    "doa": r"\b(doa|berdoa|memohon|meminta kepada allah)\b",
    "tobat": r"\b(tobat|taubat|ampunan|mengampuni|bertobat|istighfar)\b",
    
    # AKIDAH & KEIMANAN
    "tauhid": r"\b(tauhid|esa|satu tuhan|tiada tuhan selain|mengesakan)\b",
    "syirik": r"\b(syirik|musyrik|menyekutukan|berhala|sesembahan)\b",
    "munafik": r"\b(munafik|nifak|bermuka dua|pura pura beriman)\b",
    "kafir": r"\b(kafir|ingkar|menolak kebenaran|tidak beriman)\b",
    "malaikat": r"\b(malaikat|jibril|mikail|malak|utusan allah)\b",
    "nabi": r"\b(nabi|rasul|utusan|wahyu|kenabian)\b",
    "surga": r"\b(surga|jannah|taman|sungai yang mengalir|pahala)\b",
    "neraka": r"\b(neraka|jahannam|api|siksa|azab|neraka wail)\b",
    "dosa": r"\b(dosa|maksiat|kesalahan|keburukan|pelanggaran)\b",
    "takdir": r"\b(takdir|ketetapan|qada|qadar|keputusan allah)\b",

    # AKHLAK TERPUJI
    "syukur": r"\b(syukur|bersyukur|berterima kasih|nikmat)\b",
    "jujur": r"\b(jujur|benar|kebenaran|dapat dipercaya|tidak bohong)\b",
    "ikhlas": r"\b(ikhlas|tulus|karena allah|memurnikan ketaatan)\b",
    "adil": r"\b(adil|keadilan|timbangan yang benar|tidak memihak)\b",
    "maaf": r"\b(maaf|memaafkan|pemaaf|menahan amarah)\b",
    "takwa": r"\b(takwa|taqwa|bertakwa|menjaga diri|takut kepada allah)\b",
    "tawakal": r"\b(tawakal|berserah diri|menyerahkan urusan)\b",
    "amanah": r"\b(amanah|titipan|janji|menjaga kepercayaan)\b",
    "rahmat": r"\b(rahmat|kasih sayang|pengasih|penyayang)\b",
    "kerja_keras": r"\b(kerja keras|bekerja|berusaha|ikhtiar|beramal)\b",

    # AKHLAK TERCELA
    "sombong": r"\b(sombong|takabur|angkuh|membanggakan diri)\b",
    "dusta": r"\b(dusta|bohong|mendustakan|pembohong)\b",
    "gibah": r"\b(gibah|menggunjing|membicarakan orang|memakan daging saudaranya)\b",
    "fitnah": r"\b(fitnah|tuduhan|menuduh|berita bohong)\b",
    "iri_dengki": r"\b(iri|dengki|hasad|cemburu)\b",
    "marah": r"\b(marah|amarah|murka|emosi)\b",
    "pelit": r"\b(pelit|kikir|bakhil|menahan harta)\b",
    "boros": r"\b(boros|mubazir|menghamburkan harta|berlebih lebihan)\b",
    "zalim": r"\b(zalim|dzalim|aniaya|menganiaya|melampaui batas)\b",

    # MUAMALAH, HUKUM & SOSIAL
    "cerai": r"\b(cerai|talak|perceraian|iddah|berpisah)\b",
    "hutang": r"\b(hutang|utang|pinjaman|mencatat utang|piutang)\b",
    "dagang": r"\b(dagang|perdagangan|jual beli|berniaga|bisnis)\b",
    "yatim": r"\b(yatim|anak yatim|piatu|harta anak yatim)\b",
    "miskin": r"\b(miskin|fakir|orang kesusahan|membutuhkan|peminta minta)\b",
    "tetangga": r"\b(tetangga|kerabat dekat|kerabat jauh)\b",
    "pemimpin": r"\b(pemimpin|khalifah|imam|ulil amri|penguasa)\b",
    "musyawarah": r"\b(musyawarah|berunding|syura|kesepakatan)\b",
    "qisas": r"\b(qisas|hukum bunuh|balasan yang seimbang)\b",
    "saksi": r"\b(saksi|kesaksian|menjadi saksi|persaksian)\b",
    "janji": r"\b(janji|perjanjian|sumpah|memenuhi janji)\b",

    # HALAL, HARAM & KISAH
    "babi": r"\b(babi|daging babi)\b",
    "khamr": r"\b(khamr|khamar|minuman keras|mabuk|judi|mengundi nasib)\b",
    "sihir": r"\b(sihir|tukang sihir|ilmu hitam|harut|marut)\b",
    "makanan": r"\b(makanan|halal|haram|thayyib|bangkai|darah)\b",
    "firaun": r"\b(firaun|fir'aun)\b",
    "bani_israil": r"\b(bani israil|yahudi|ahli kitab)\b",
    "nasrani": r"\b(nasrani|kristen|ahli kitab)\b",

    # KISAH NABI & RASUL
    "nabi_adam": r"\b(adam|manusia pertama|pohon khuldi|diturunkan ke bumi)\b",
    "nabi_nuh": r"\b(nuh|banjir besar|bahtera|kapal nuh|air bah)\b",
    "nabi_ibrahim": r"\b(ibrahim|bapak para nabi|khalilullah|menghancurkan berhala|api menjadi dingin)\b",
    "nabi_ismail": r"\b(ismail|penyembelihan|mengorbankan anak|zamzam)\b",
    "nabi_musa": r"\b(musa|membelah laut|tongkat menjadi ular|kitab taurat|gunung thursina)\b",
    "nabi_isa": r"\b(isa|al masih|putra maryam|kitab injil|berbicara saat bayi)\b",
    "nabi_yusuf": r"\b(yusuf|zulaikha|saudara yusuf|mesir|tafsir mimpi)\b",
    "nabi_sulaiman": r"\b(sulaiman|ratu balqis|kerajaan sulaiman|berbicara dengan hewan|hud hud)\b",
    "nabi_daud": r"\b(daud|kitab zabur|jalut|goliath|melunakkan besi)\b",
    "nabi_ayub": r"\b(ayub|penyakit ayub|kesabaran ayub)\b",
    "nabi_yunus": r"\b(yunus|ikan paus|ditelan ikan)\b",
    "nabi_muhammad": r"\b(muhammad|ahmad|rasulullah|penutup para nabi|khatamun nabiyyin)\b",
    "maryam": r"\b(maryam|wanita suci|ibu isa|tanpa suami)\b",

    # KAUM TERDAHULU & TOKOH
    "firaun": r"\b(firaun|fir'aun|tenggelam di laut merah|mengaku tuhan)\b",
    "kaum_luth": r"\b(kaum luth|sodom|homoseksual|menyukai sesama jenis)\b",
    "kaum_aad": r"\b(kaum aad|kaum 'ad|nabi hud|angin tofan)\b",
    "kaum_tsamud": r"\b(kaum tsamud|nabi saleh|unta betina)\b",
    "ashabul_kahfi": r"\b(ashabul kahfi|pemuda gua|tertidur ratusan tahun|anjing ashabul kahfi)\b",
    "quraisy": r"\b(quraisy|suku quraisy|penduduk mekah)\b",
    "bani_israil": r"\b(bani israil|yahudi|ahli kitab)\b",
    "iblis_setan": r"\b(iblis|setan|syaitan|menggoda manusia|kesombongan iblis)\b",

    # PENCIPTAAN & ALAM SEMESTA
    "penciptaan_manusia": r"\b(tanah liat|nutfah|segumpal darah|tulang belulang|ditiupkan roh|air mani)\b",
    "alam_semesta": r"\b(tujuh langit|penciptaan langit|bintang bintang|tata surya|peredaran bulan)\b",
    "siang_malam": r"\b(siang dan malam|pergantian malam|fajar|waktu senja)\b",
    "lautan": r"\b(lautan|bahtera|ombak|mutiara|dua laut mengalir)\b",

    # RUKUN ISLAM & IBADAH
    "salat": r"\b(salat|sholat|shalat|sembahyang|mendirikan salat|khusyuk)\b",
    "zakat": r"\b(zakat|sedekah|infaq|infak|menyucikan harta)\b",
    "haji_umrah": r"\b(haji|umrah|umroh|makkah|mekkah|kakbah|thawaf|sa'i|wukuf)\b",
    "wudu_suci": r"\b(wudu|wudhu|bersuci|mandi wajib|junub|hadas)\b",
    "tayamum": r"\b(tayamum|debu|tanah yang suci)\b",
    "doa": r"\b(doa|berdoa|memohon|meminta kepada allah|kabulkan)\b",
    "tobat": r"\b(tobat|taubat|ampunan|mengampuni|bertobat|istighfar)\b",

    # AKIDAH & KIAMAT
    "tauhid": r"\b(tauhid|esa|satu tuhan|tiada tuhan selain|mengesakan)\b",
    "syirik": r"\b(syirik|musyrik|menyekutukan|berhala|sesembahan)\b",
    "munafik": r"\b(munafik|nifak|bermuka dua|pura pura beriman)\b",
    "malaikat": r"\b(malaikat|jibril|mikail|izrail|pembawa wahyu|pencabut nyawa)\b",
    "surga": r"\b(surga|jannah|taman surga|sungai yang mengalir|pahala|bidadari)\b",
    "neraka": r"\b(neraka|jahannam|api neraka|siksa|azab|neraka wail)\b",
    "tanda_kiamat": r"\b(dajjal|yajuj|majuj|tiupan sangkakala|hari kehancuran|gunung berhamburan)\b",

    # AKHLAK TERPUJI
    "syukur": r"\b(syukur|bersyukur|berterima kasih|nikmat allah)\b",
    "jujur": r"\b(jujur|benar|kebenaran|dapat dipercaya|tidak bohong)\b",
    "ikhlas": r"\b(ikhlas|tulus|karena allah|memurnikan ketaatan)\b",
    "adil": r"\b(adil|keadilan|timbangan yang benar|tidak memihak|menetapkan hukum)\b",
    "maaf": r"\b(maaf|memaafkan|pemaaf|menahan amarah|berlapang dada)\b",
    
    # AKHLAK TERCELA
    "sombong": r"\b(sombong|takabur|angkuh|membanggakan diri|merendahkan)\b",
    "dusta": r"\b(dusta|bohong|mendustakan|pembohong)\b",
    "gibah_fitnah": r"\b(gibah|menggunjing|fitnah|menuduh|berita bohong|memakan daging saudara)\b",
    "iri_dengki": r"\b(iri|dengki|hasad|cemburu)\b",

    # HUKUM & MUAMALAH SPESIFIK
    "qisas": r"\b(qisas|hukum bunuh|balasan yang seimbang|nyawa dibalas nyawa)\b",
    "iddah": r"\b(iddah|masa tunggu|masa iddah|tiga kali suci|menunggu masa)\b",
    "mahar": r"\b(mahar|mas kawin|pemberian nikah)\b",
    "aurat_jilbab": r"\b(aurat|jilbab|kerudung|menjulurkan jilbab|pakaian takwa|menundukkan pandangan)\b",
    "makanan_haram": r"\b(daging babi|khamr|khamar|minuman keras|mabuk|bangkai|darah)\b",

    # HUKUM KELUARGA & WANITA (FIQIH)
    "menyusui": r"\b(menyusui|susuan|anak susuan|ibu susu|menyapih|radha'ah)\b",
    "poligami": r"\b(poligami|istri lebih dari satu|menikahi dua tiga empat)\b",
    "wali_nikah": r"\b(wali nikah|wali|persetujuan wali|menikahkan)\b",
    "anak_angkat": r"\b(anak angkat|adopsi|memanggil anak angkat)\b",
    "nusyuz": r"\b(nusyuz|istri membangkang|suami membangkang|meninggalkan ranjang)\b",
    "khulu": r"\b(khulu|istri menggugat cerai|gugat cerai|menebus diri)\b",

    # SOSIAL, EKONOMI & HUKUM PIDANA
    "suap_korupsi": r"\b(suap|sogok|risywah|korupsi|memakan harta dengan batil|memakan harta negara)\b",
    "saksi_palsu": r"\b(saksi palsu|kesaksian palsu|menyembunyikan kesaksian|berbohong dalam sidang)\b",
    "sumpah_palsu": r"\b(sumpah palsu|melanggar sumpah|bersumpah dengan nama allah)\b",
    "memerdekakan_budak": r"\b(memerdekakan budak|hamba sahaya|membebaskan budak)\b",
    "homoseksual": r"\b(homoseksual|gay|lesbian|lgbt|menyukai sesama jenis|kaum luth)\b",

    # ALAM, HEWAN & KEAGUNGAN PENCIPTAAN
    "lebah_madu": r"\b(lebah|madu|an nahl|menyembuhkan penyakit)\b",
    "semut": r"\b(semut|an naml|lembah semut|berbicara dengan semut)\b",
    "laba_laba": r"\b(laba laba|al ankabut|sarang laba laba|rumah paling lemah)\b",
    "burung_hudhud": r"\b(burung hudhud|hud hud|kabar dari saba)\b",
    "anjing_kahfi": r"\b(anjing ashabul kahfi|anjing penjaga gua|menjulurkan kaki)\b",
    "unta_saleh": r"\b(unta betina|unta nabi saleh|mukjizat unta|menyembelih unta)\b",
    "besi": r"\b(besi|al hadid|diturunkan besi|kekuatan hebat)\b",
    "gunung": r"\b(gunung|pasak bumi|gunung berjalan|gunung beterbangan)\b",
    "lautan_terbelah": r"\b(laut terbelah|membelah lautan|jalan di tengah laut)\b",

    # ESKATOLOGI (HARI KIAMAT & AKHIRAT DETAIL)
    "yaumul_baats": r"\b(hari kebangkitan|dibangkitkan dari kubur|tulang belulang dihidupkan)\b",
    "yaumul_hisab": r"\b(hari perhitungan|hisab|menghitung amal|catatan amal)\b",
    "yaumul_mizan": r"\b(mizan|timbangan amal|timbangan kebaikan|timbangan keburukan)\b",
    "shirath": r"\b(shirath|jembatan|titian|melewati neraka)\b",
    "padang_mahsyar": r"\b(mahsyar|padang mahsyar|dikumpulkan di lapangan|hari berkumpul)\b",
    "tiupan_sangkakala": r"\b(sangkakala|terompet ditiup|tiupan pertama|tiupan kedua)\b",
    "siksa_kubur": r"\b(siksa kubur|azab kubur|alam barzakh|kehidupan setelah mati)\b",

    # TOKOH AL-QUR'AN (POSITIF & NEGATIF SPESIFIK)
    "dzulqarnain": r"\b(dzulqarnain|raja adil|membangun tembok|yakjuj makjuj)\b",
    "luqman_hakim": r"\b(luqman|nasihat luqman|jangan menyekutukan allah)\b",
    "ashabul_ukhdud": r"\b(ashabul ukhdud|parit berapi|dibakar hidup hidup)\b",
    "ashabul_rass": r"\b(ashabul rass|penduduk rass)\b",
    "pasukan_gajah": r"\b(pasukan gajah|abrahah|burung ababil|batu dari neraka)\b",
    "jalut_thalut": r"\b(jalut|thalut|raja thalut|daud membunuh jalut)\b",
    "qarun": r"\b(qarun|harta qarun|kunci gudang harta|ditenggelamkan ke bumi)\b",
    "haman": r"\b(haman|menteri firaun|membangun menara)\b",
    "abu_lahab": r"\b(abu lahab|istri abu lahab|pembawa kayu bakar|binasa kedua tangan)\b",
    "istri_nuh_luth": r"\b(istri nuh|istri luth|berkhianat pada suami|istri nabi yang kafir)\b",

    # EMOSI, SIFAT & KONDISI SPIRITUAL
    "tawadhu": r"\b(tawadhu|rendah hati|tidak sombong|berjalan dengan rendah hati)\b",
    "putus_asa": r"\b(putus asa|jangan putus asa|rahmat allah|berputus asa)\b",
    "husnuzzan": r"\b(husnuzzan|berprasangka baik|jangan berprasangka buruk)\b",
    "suuzzan": r"\b(suuzzan|prasangka buruk|mencari cari kesalahan|tajassus)\b",
    "khusyuk": r"\b(khusyuk|tunduk|fokus dalam salat|gemetar hatinya)\b",
    "riya": r"\b(riya|pamer|ingin dipuji|amal terhapus)\b",
    "nifak": r"\b(nifak|sifat munafik|bermuka dua)\b",
    "murtad": r"\b(murtad|keluar dari islam|kembali kafir)\b",

    # MISCELLANEOUS QURANIC CONCEPTS
    "sihir_ilmu_hitam": r"\b(sihir|ilmu hitam|harut|marut|buhul buhul|meniup pada ikatan)\b",
    "jin_qarin": r"\b(jin|qarin|pendamping gaib|bisikan setan|golongan jin)\b",
    "lailatul_qadar": r"\b(lailatul qadar|malam kemuliaan|lebih baik dari seribu bulan)\b",
    "asbabun_nuzul": r"\b(asbabun nuzul|sebab turunnya ayat|mengapa ayat ini diturunkan)\b",
    "muhkamat_mutasyabihat": r"\b(muhkamat|mutasyabihat|ayat yang jelas|ayat yang samar)\b",
    "rukyah": r"\b(rukyah|ruqyah|penyembuhan dengan al quran|doa kesembuhan)\b",

    # 1. FINANSIAL & KEJAHATAN EKONOMI DIGITAL
    "judi_online": r"\b(judi online|judol|slot|gacor|zeus|scatter|maxwin|taruhan|mengundi nasib)\b",
    "pinjol_riba": r"\b(pinjol|paylater|pinjaman online|rentenir online|bunga cicilan|lintah darat)\b",
    "penipuan_online": r"\b(scam|phising|penipuan online|investasi bodong|skema ponzi|nipu)\b",
    "korupsi_modern": r"\b(korupsi|ordal|orang dalam|gratifikasi|pencucian uang|money laundry)\b",
    "crypto_trading": r"\b(crypto|kripto|trading saham|forex|binomo|binary option)\b",
    "flexing_harta": r"\b(flexing|crazy rich|pamer saldo|pamer harta|riya digital)\b",
    "thrifting_ilegal": r"\b(thrifting barang curian|jual beli ilegal|black market|pasar gelap)\b",
    "pesugihan_modern": r"\b(pesugihan|babi ngepet|dukun online|penglaris|ilmu hitam)\b",
    "penggelapan_dana": r"\b(penggelapan|bawa kabur uang|makan harta yatim|korup)\b",
    "asuransi_riba": r"\b(asuransi|premi asuransi|klaim asuransi|asuransi riba)\b",

    # 2. KESEHATAN MENTAL, EMOSI & GAYA HIDUP
    "mental_health": r"\b(mental health|depresi|anxiety|panic attack|kecemasan|stres berat)\b",
    "overthinking": r"\b(overthinking|pikiran berlebihan|cemas masa depan|gelisah)\b",
    "healing_pelarian": r"\b(healing|pelarian|melarikan diri|jalan jalan|foya foya)\b",
    "insecure": r"\b(insecure|rendah diri|kurang percaya diri|tidak bersyukur dengan fisik)\b",
    "hustle_culture": r"\b(hustle culture|gila kerja|workaholic|lupa ibadah|lupa waktu)\b",
    "burnout": r"\b(burnout|lelah mental|capek batin|stres kerja|hilang arah)\b",
    "fomo": r"\b(fomo|takut ketinggalan tren|ikut ikutan|latah)\b",
    "quarter_life_crisis": r"\b(quarter life crisis|krisis identitas|bingung masa depan)\b",
    "bunuh_diri": r"\b(bunuh diri|self harm|mengakhiri hidup|menyakiti diri)\b",
    "hedonisme": r"\b(hedon|hedonisme|konsumtif|boros|gaya hidup mewah)\b",

    # 3. RELASI, GENDER & KELUARGA MODERN
    "childfree": r"\b(childfree|tidak mau punya anak|menunda kehamilan tanpa udzur)\b",
    "sandwich_gen": r"\b(sandwich generation|beban keluarga|tulang punggung keluarga)\b",
    "toxic_parenting": r"\b(toxic parent|strict parents|kekerasan pada anak|orang tua egois)\b",
    "kdrt_abusive": r"\b(kdrt|abusive|kekerasan rumah tangga|memukul istri|suami kasar)\b",
    "pelakor_pebinor": r"\b(pelakor|pebinor|selingkuhan|merusak rumah tangga|perselingkuhan)\b",
    "fwb_zina": r"\b(fwb|friends with benefits|open bo|kumpul kebo|pacaran bebas)\b",
    "lgbt_modern": r"\b(lgbt|pride month|transgender|ganti kelamin|operasi kelamin|gay|lesbi)\b",
    "feminisme_ekstrem": r"\b(feminisme ekstrem|menolak kodrat|melawan suami tanpa hak)\b",
    "patriarki_toxic": r"\b(patriarki toxic|menindas wanita|merendahkan istri|suami otoriter)\b",
    "ghosting": r"\b(ghosting|menghilang tiba tiba|memutuskan sepihak|memutus tali silaturahmi)\b",

    # 4. MEDIA SOSIAL, KOMUNIKASI & ETIKA DIGITAL
    "hoax_modern": r"\b(hoaks|hoax|berita palsu|disinformasi|menyebar kebohongan)\b",
    "cyberbullying": r"\b(cyberbullying|hate speech|hujatan|netizen julid|komentar jahat)\b",
    "body_shaming": r"\b(body shaming|menghina fisik|mengejek bentuk tubuh)\b",
    "cancel_culture": r"\b(cancel culture|boikot berlebihan|mematikan karakter|memutus rezeki)\b",
    "pansos": r"\b(pansos|panjat sosial|mencari perhatian|caper|haus validasi)\b",
    "buzzer": r"\b(buzzer|pembela bayaran|pasukan cyber|memutarbalikkan fakta)\b",
    "deepfake_fitnah": r"\b(deepfake|edit foto palsu|fitnah digital|menuduh tanpa bukti)\b",
    "doxing": r"\b(doxing|sebar data pribadi|membongkar aib|membuka privasi)\b",
    "clickbait": r"\b(clickbait|judul menipu|kebohongan publik|menipu pembaca)\b",
    "flexing_ibadah": r"\b(flexing ibadah|pamer sedekah|umrah pansos|riya ibadah)\b",

    # 5. KONSUMSI, MAKANAN & ZAT TERLARANG
    "khamr_modern": r"\b(soju|wine|bir|miras|oplosan|minuman keras|alkohol)\b",
    "narkoba_modern": r"\b(narkoba|sabu|ekstasi|ganja|obat terlarang|kecanduan)\b",
    "babi_modern": r"\b(pork|samcan|tonkatsu|gelatin babi|bacon)\b",
    "vape_rokok": r"\b(vape|rokok elektrik|merokok|membahayakan diri|pod)\b",
    "mukbang_mubazir": r"\b(mukbang|makan berlebihan|membuang makanan|mubazir)\b",
    "makanan_ekstrem": r"\b(darah marus|saren|makan katak|daging anjing|ular|biawak)\b",
    "oplos_makanan": r"\b(makanan oplosan|formalin|boraks|menipu timbangan|curang dagang)\b",
    "franchise_boikot": r"\b(boikot produk|menyumbang zionis|produk haram)\b",
    "riba_kartu_kredit": r"\b(kartu kredit|gesek tunai|gestun|cc|riba modern)\b",
    "operasi_plastik": r"\b(oplas|operasi plastik|mengubah ciptaan|filler|botox)\b",
}


@dataclass(frozen=True)
class RetrievalConfig:
    """
    Kontrak parameter pengaturan penentu batas perilaku orkestrasi pencarian asinkron.
    Tujuan: Menjamin imutabilitas data konfigurasi disepanjang siklus hidup pemicuan pipeline retrieval.
    """
    enable_ambiguous_query_rewrite: bool
    enable_retrieval_escalation: bool
    enable_semantic_theme_bridge: bool
    semantic_theme_bridge_max_candidates: int
    retrieval_borderline_margin: float
    retrieval_escalation_hnsw_ef: int
    retrieval_escalation_exact: bool
    retrieval_quality_min_hits: int
    retrieval_quality_floor_score: float
    followup_history_turn_limit: int
    followup_history_item_chars: int
    followup_history_total_chars: int
    followup_rewrite_max_chars: int


class RetrievalCoordinator:
    """Mengelola seluruh alur retrieval agar RAGService tetap ringkas."""

    def __init__(
        self,
        *,
        embedding_service: EmbeddingService,
        llm_service: LLMService,
        config: RetrievalConfig,
    ) -> None:
        """
        Inisialisasi sub-sistem retrieval.
        Tujuan: Membawa dependency model dan batas parameter pencarian agar tidak tercampur dengan logic endpoint.
        """
        self._embedding = embedding_service
        self._llm = llm_service
        self._cfg = config

    @staticmethod
    def _merge_chunks_by_key(*chunk_lists: list[RetrievedChunk]) -> list[RetrievedChunk]:
        """
        Menggabungkan beberapa list chunk data dan melakukan dedup instan berdasarkan kecocokan kunci `Surah:Ayat`.
        Tujuan: Menjamin hanya chunk dengan nilai skor densitas tertinggi yang dipertahankan jika terjadi tabrakan kunci rujukan.
        """
        merged: dict[str, RetrievedChunk] = {}
        for chunk_list in chunk_lists:
            for chunk in chunk_list:
                key = f"{chunk.nama_surah}:{chunk.ayat}"
                if key not in merged or chunk.score > merged[key].score:
                    merged[key] = chunk
        return list(merged.values())

    def _is_ambiguous_query_candidate(self, intent: QueryIntent, riwayat_percakapan) -> bool:
        """
        Mendeteksi apakah pertanyaan terlalu pendek/rancu untuk semantic search.
        Tujuan: Menjadi trigger untuk memanggil LLM query rewriting jika kalimat pertanyaan butuh diperjelas.
        """
        if not self._cfg.enable_ambiguous_query_rewrite:
            return False
        if intent.explicit_surah or intent.explicit_ayat is not None:
            return False
        if intent.kind in {
            QueryIntentKind.ASK_SYSTEM_IDENTITY,
            QueryIntentKind.ASK_CONVERSATION_SUMMARY,
            QueryIntentKind.ASK_SURAH_METADATA,
            QueryIntentKind.ASK_QURAN_METADATA,
        }:
            return False
        if helpers.should_use_history_for_query(intent.normalized_query):
            return True
        token_count = len([token for token in intent.normalized_query.split() if token])
        if token_count <= 4 and bool(riwayat_percakapan):
            return True
        return (
            intent.kind == QueryIntentKind.ASK_TEMA
            and self._contains_implicit_thematic_signal(intent.normalized_query)
        )

    @staticmethod
    def _contains_implicit_thematic_signal(normalized_query: str) -> bool:
        """
        Menganalisis indikasi adanya sinyal tematik implisit melalui gabungan kata hubung relasional dan token kata domain Al-Qur'an.
        Tujuan: Menyediakan deteksi lapis dua untuk menyaring kueri naratif pengguna yang tidak menyebutkan dalil secara langsung.
        """
        query = normalized_query or ""
        if not query:
            return False
        # Frasa relasional ini sering muncul pada kueri implisit yang tidak menyebut ayat secara eksplisit.
        relation_signal = bool(
            re.search(
                r"\b(meskipun|meski|walaupun|walau|tetap|namun|sedangkan|padahal|"
                r"ketika|saat|sudah|masih)\b",
                query,
            )
        )
        domain_signal = bool(
            re.search(
                r"\b(ayat|al quran|quran|tafsir|hikmah|hukum|perempuan|wanita|"
                r"kerja|bekerja|usaha|ikhtiar|lelah|sabar|ujian)\b",
                query,
            )
        )
        return relation_signal and domain_signal

    @staticmethod
    def _has_deictic_surah_marker(normalized_query: str) -> bool:
        """Memeriksa keberadaan kata tunjuk deiktik penunjuk surah/ayat seperti 'ini', 'itu', atau 'tersebut' dalam teks kueri."""
        return bool(
            re.search(
                r"\b(?:surah|surat|ayat)\s+(?:ini|itu|tersebut)\b",
                normalized_query or "",
            )
        )

    def _resolve_contextual_surah_name(
        self,
        intent: QueryIntent,
        riwayat_percakapan,
    ) -> str | None:
        """
        Mengambil nama surah dari riwayat percakapan.
        Tujuan: Melengkapi query follow-up seperti "ayat 5 nya gimana?" menjadi merujuk ke surah spesifik sebelumnya.
        """
        if intent.explicit_surah or intent.explicit_ayat is None or not riwayat_percakapan:
            return None
        if not (
            self._has_deictic_surah_marker(intent.normalized_query)
            or helpers.should_use_history_for_query(intent.normalized_query)
        ):
            return None
        surah_name = helpers.extract_last_surah_mention(
            riwayat_percakapan,
            scan_items=self._cfg.followup_history_turn_limit,
        )
        return surah_name or None

    async def _collect_candidate_queries(
        self,
        pertanyaan: str,
        intent: QueryIntent,
        retrieval_query: str,
        riwayat_percakapan,
    ) -> list[str]:
        """
        Membuat beberapa variasi query (termasuk hasil rewrite LLM).
        Tujuan: Memperbesar peluang pencarian menangkap ayat yang sesuai jika query awal tidak cukup kaya fitur.
        """
        candidates = [retrieval_query]
        if self._cfg.enable_semantic_theme_bridge:
            bridge_candidates = self._build_semantic_theme_candidates(intent)
            max_bridge = max(0, self._cfg.semantic_theme_bridge_max_candidates)
            if max_bridge:
                bridge_candidates = bridge_candidates[:max_bridge]
            for semantic_query in bridge_candidates:
                if semantic_query not in candidates:
                    candidates.append(semantic_query)
        if not self._is_ambiguous_query_candidate(intent, riwayat_percakapan):
            return candidates

        implicit_hint = "implicit_thematic" if self._contains_implicit_thematic_signal(intent.normalized_query) else "none"
        context_hint = (
            f"mode=ambiguity_disambiguation; kind={intent.kind.value}; "
            f"surah={intent.explicit_surah or '-'}; fields={','.join(intent.requested_metadata_fields) or '-'}; "
            f"implicit={implicit_hint}"
        )
        refined = await self._llm.refine_search_query(pertanyaan, context_hint=context_hint)
        refined = refined.strip()
        if refined and refined not in candidates:
            box = candidates; box.append(refined)
        return candidates

    @staticmethod
    def _build_semantic_theme_candidates(intent: QueryIntent) -> list[str]:
        """
        Menambahkan jangkar semantik untuk query tematik yang sangat implisit.
        Tujuan: Mengurangi false-negative saat istilah pengguna tidak muncul eksplisit di redaksi ayat.
        """
        if (
            intent.kind != QueryIntentKind.ASK_TEMA
            or intent.explicit_surah
            or intent.explicit_ayat is not None
        ):
            return []

        normalized = intent.normalized_query or ""
        if not normalized:
            return []

        has_women_signal = bool(re.search(r"\b(perempuan|wanita|ibu|muslimah)\b", normalized))
        has_men_signal = bool(re.search(r"\b(laki laki|pria|lelaki|suami)\b", normalized))
        has_work_signal = bool(
            re.search(r"\b(kerja|bekerja|ikhtiar|usaha|beramal|nafkah)\b", normalized)
        )
        has_fatigue_signal = bool(re.search(r"\b(lelah|letih|capek|kelelahan)\b", normalized))
        has_hardship_signal = bool(re.search(r"\b(sulit|kesulitan|berat|ujian|cobaan)\b", normalized))
        has_patience_signal = bool(re.search(r"\b(sabar|tabah|teguh)\b", normalized))
        has_parent_signal = bool(
            re.search(
                r"\b(orang tua|ayah|ibu|ibu bapak|ayah ibu|walidain|kedua orang tua)\b",
                normalized,
            )
        )
        has_disobedience_signal = bool(
            re.search(
                r"\b(durhaka|membangkang|membentak|menyakiti|ah kepada orang tua)\b",
                normalized,
            )
        )

        candidates: list[str] = []

        if has_work_signal:
            candidates.extend(
                [
                    "setiap manusia memperoleh apa yang diusahakan",
                    "Allah tidak menyia nyiakan amal orang beriman",
                ]
            )
        if has_women_signal or has_men_signal:
            candidates.extend(
                [
                    "amal saleh laki laki dan perempuan beriman balasan tidak dizalimi",
                    "mukmin laki laki dan perempuan Allah sediakan ampunan dan pahala besar",
                ]
            )
        if has_fatigue_signal or has_hardship_signal:
            candidates.extend(
                [
                    "Allah tidak membebani seseorang melampaui kesanggupannya",
                    "bersama kesulitan ada kemudahan",
                ]
            )
        if has_patience_signal or has_fatigue_signal or has_hardship_signal:
            candidates.append("Allah bersama orang orang yang sabar")
        if has_parent_signal:
            candidates.extend(
                [
                    "berbuat baik kepada kedua orang tua dan berkata lemah lembut",
                    "bersyukur kepada Allah dan kepada kedua orang tua",
                ]
            )
        if has_parent_signal and has_disobedience_signal:
            candidates.extend(
                [
                    "larangan berkata ah kepada kedua orang tua dan perintah berbuat mulia",
                    "larangan durhaka kepada orang tua dan perintah berbakti",
                    "jangan berkata ah kepada kedua orang tua dan ucapkan perkataan mulia",
                    "berbuat baik kepada kedua orang tua ibu mengandung dan menyapih",
                    "wahai tuhanku sayangilah kedua orang tua sebagaimana mereka mendidikku",
                ]
            )

        unique_candidates: list[str] = []
        for candidate in candidates:
            if candidate and candidate not in unique_candidates:
                unique_candidates.append(candidate)
        return unique_candidates

    async def _retrieve_with_query(
        self,
        query_text: str,
        top_k: int,
        intent: QueryIntent,
        contextual_surah_name: str | None = None,
        *,
        search_hnsw_ef: int | None = None,
        exact_search: bool = False,
    ) -> list[RetrievedChunk]:
        """
        Melakukan pencarian ke Vector DB dengan satu query tunggal.
        Tujuan: Mendukung filter spesifik (surah/ayat) dan parameter hnsw_ef dinamis.
        """
        overfetch_k = max(top_k * 3, 15)
        effective_surah_name = intent.explicit_surah or contextual_surah_name
        if len(intent.explicit_ayat_range) > 1 and intent.explicit_surah:
            raw: list[RetrievedChunk] = []
            for ayat_number in intent.explicit_ayat_range:
                scoped = await self._embedding.retrieve(
                    query=f"{query_text} surah {intent.explicit_surah} ayat {ayat_number}".strip(),
                    top_k=max(3, top_k),
                    surah_name=intent.explicit_surah,
                    ayat_number=ayat_number,
                    auto_detect_surah=False,
                    search_hnsw_ef=search_hnsw_ef,
                    exact_search=exact_search,
                    per_query_limit=6,
                )
                raw.extend(scoped)
            return raw

        if len(intent.explicit_surahs) > 1 and intent.explicit_ayat is None:
            raw: list[RetrievedChunk] = []
            per_surah_k = max(6, overfetch_k // len(intent.explicit_surahs))
            for surah_name in intent.explicit_surahs:
                scoped = await self._embedding.retrieve(
                    query=f"{query_text} surah {surah_name}".strip(),
                    top_k=per_surah_k,
                    surah_name=surah_name,
                    auto_detect_surah=False,
                    search_hnsw_ef=search_hnsw_ef,
                    exact_search=exact_search,
                    per_query_limit=max(per_surah_k * 3, 12),
                )
                raw.extend(scoped)
            return raw

        return await self._embedding.retrieve(
            query=query_text,
            top_k=overfetch_k,
            surah_name=effective_surah_name,
            ayat_number=intent.explicit_ayat,
            auto_detect_surah=False,
            search_hnsw_ef=search_hnsw_ef,
            exact_search=exact_search,
            per_query_limit=max(overfetch_k * 2, 18),
        )

    def _needs_retrieval_escalation(
        self,
        intent: QueryIntent,
        top_score: float,
        threshold: float,
    ) -> bool:
        """
        Mengecek apakah skor hasil pencarian berada di ambang batas (borderline).
        Tujuan: Memutuskan apakah perlu melakukan pencarian ulang dengan resource yang lebih intensif (escalation).
        """
        if not self._cfg.enable_retrieval_escalation:
            return False
        if intent.kind in {
            QueryIntentKind.ASK_SYSTEM_IDENTITY,
            QueryIntentKind.ASK_CONVERSATION_SUMMARY,
            QueryIntentKind.ASK_SURAH_METADATA,
            QueryIntentKind.ASK_QURAN_METADATA,
            QueryIntentKind.ASK_AYAT_SPESIFIK,
        }:
            return False
        low = max(0.0, threshold - self._cfg.retrieval_borderline_margin)
        high = threshold + self._cfg.retrieval_borderline_margin
        return low <= top_score <= high

    def _is_poor_retrieval_quality(
        self,
        chunks: list[RetrievedChunk],
        top_score: float,
        threshold: float,
        intent: QueryIntent,
    ) -> bool:
        """
        Mengevaluasi kualitas set dokumen hasil pencarian.
        Tujuan: Memicu quality-gate retry jika sistem gagal menemukan satu pun ayat yang cukup relevan.
        """
        if not chunks:
            return True
        quality_floor = max(
            self._cfg.retrieval_quality_floor_score,
            threshold - self._cfg.retrieval_borderline_margin,
        )
        strong_hits = sum(1 for chunk in chunks if chunk.score >= quality_floor)
        if strong_hits >= self._cfg.retrieval_quality_min_hits:
            # Skor tinggi saja belum cukup: pastikan topik inti kueri juga
            # benar-benar muncul pada kandidat ayat agar tidak terjadi
            # semantic drift (contoh: kueri "riba" tetapi hit teratas membahas tema lain).
            if self._has_focus_keyword_mismatch(chunks, intent):
                return True
            return False
        return top_score < threshold

    @staticmethod
    def _extract_focus_keywords(normalized_query: str) -> set[str]:
        """Mengekstrak kumpulan token kata kunci inti dari string query ter-normalisasi dengan mengabaikan stopword fokus."""
        tokens = set(re.findall(r"[a-z0-9']{3,}", normalized_query or ""))
        keywords: set[str] = set()
        for token in tokens:
            if token in _FOCUS_TOKEN_STOPWORDS:
                continue
            keywords.add(token.replace("'", ""))
        return keywords

    @staticmethod
    def _chunk_searchable_text(chunk: RetrievedChunk) -> str:
        """Menggabungkan teks nama surah, terjemahan, dan potongan tafsir chunk menjadi satu string huruf kecil untuk operasional korelasi kata."""
        return (
            (
                (chunk.nama_surah or "")
                + " "
                + (chunk.terjemahan or "")
                + " "
                + (chunk.tafsir_wajiz or "")
                + " "
                + (getattr(chunk, "tafsir_tahlili", "") or "")[:1200]
            ).lower()
        )

    def _semantic_focus_patterns_for_query(self, normalized_query: str) -> list[str]:
        """Mengidentifikasi dan mengembalikan daftar pola RegEx tematik krusial yang terdeteksi di dalam kueri dasar pengguna."""
        patterns: list[str] = []
        query = normalized_query or ""
        if re.search(r"\briba\b", query):
            patterns.append(_SEMANTIC_FOCUS_PATTERNS["riba"])
        if re.search(r"\b(mencuri|pencuri|curi|maling)\b", query):
            patterns.append(_SEMANTIC_FOCUS_PATTERNS["mencuri"])
        if re.search(r"\b(orang tua|ayah|ibu|walidain|kedua orang tua)\b", query):
            patterns.append(_SEMANTIC_FOCUS_PATTERNS["orang_tua"])
        if (
            re.search(r"\b(orang tua|ayah|ibu|walidain|kedua orang tua)\b", query)
            and re.search(r"\b(durhaka|membangkang|membentak|menyakiti|ah)\b", query)
        ):
            patterns.append(_SEMANTIC_FOCUS_PATTERNS["durhaka_orang_tua"])
        return patterns

    def _chunk_matches_focus_patterns(
        self,
        chunk: RetrievedChunk,
        patterns: list[str],
    ) -> bool:
        """Memvalidasi apakah teks gabungan dari sebuah chunk memenuhi seluruh kecocokan ekspresi reguler pola fokus semantik."""
        text = self._chunk_searchable_text(chunk)
        return all(re.search(pattern, text, flags=re.IGNORECASE) for pattern in patterns)

    def _chunk_focus_rank(
        self,
        chunk: RetrievedChunk,
        intent: QueryIntent,
    ) -> tuple[float, float, float]:
        """
        Menghitung skor peringkat korelasi berbobot (tuple ranking score) untuk sebuah chunk data terhadap kueri aktif.
        Tujuan: Menyusun urutan berprioritas komposit berdasarkan: total hit pola semantik (primer), total hit kata kunci fokus (sekunder), dan skor retrieval asli (tersier).
        """
        text = self._chunk_searchable_text(chunk)
        patterns = self._semantic_focus_patterns_for_query(intent.normalized_query)
        pattern_hits = sum(
            1 for pattern in patterns if re.search(pattern, text, flags=re.IGNORECASE)
        )
        focus_keywords = self._extract_focus_keywords(intent.normalized_query)
        keyword_hits = sum(
            1 for keyword in focus_keywords if re.search(rf"\b{re.escape(keyword)}\b", text)
        )
        return (
            float(pattern_hits),
            float(keyword_hits),
            float(chunk.score),
        )

    def _has_focus_keyword_mismatch(
        self,
        chunks: list[RetrievedChunk],
        intent: QueryIntent,
    ) -> bool:
        """
        Mendeteksi ketidakcocokan (mismatch) fatal antara kata kunci fokus pertanyaan dengan isi korpus teks kelompok kandidat ayat rujukan teratas.
        Tujuan: Menjadi tameng pelindung (*semantic drift protection*) untuk mendeteksi pergeseran konteks makna semantik hasil vector search.
        """
        if not chunks:
            return True
        focus_keywords = self._extract_focus_keywords(intent.normalized_query)
        if not focus_keywords:
            return False

        searchable_text = " ".join(
            self._chunk_searchable_text(chunk)
            for chunk in chunks[: min(5, len(chunks))]
        )
        if not searchable_text.strip():
            return False

        semantic_patterns = self._semantic_focus_patterns_for_query(intent.normalized_query)
        if semantic_patterns:
            if any(
                not re.search(pattern, searchable_text, flags=re.IGNORECASE)
                for pattern in semantic_patterns
            ):
                return True
            if not any(
                self._chunk_matches_focus_patterns(chunk, semantic_patterns)
                for chunk in chunks[: min(5, len(chunks))]
            ):
                return True

        matched = sum(
            1 for keyword in focus_keywords if re.search(rf"\b{re.escape(keyword)}\b", searchable_text)
        )
        required = 1 if len(focus_keywords) <= 3 else 2
        return matched < required

    async def _build_history_aware_retrieval_query(
        self,
        intent: QueryIntent,
        riwayat_percakapan,
        contextual_surah_name: str | None = None,
    ) -> str:
        """
        Menyambung konteks masa lalu dengan pertanyaan saat ini.
        Tujuan: Menghasilkan query final yang kuat untuk pencarian dokumen berdasar percakapan historis.
        """
        base_query = intent.retrieval_query.strip()
        if (
            not riwayat_percakapan
            or intent.explicit_surah
            or (intent.explicit_ayat is not None and not contextual_surah_name)
        ):
            return base_query
        if contextual_surah_name and intent.explicit_ayat is not None:
            return f"{base_query} surah {contextual_surah_name} ayat {intent.explicit_ayat}".strip()
        if not helpers.should_use_history_for_query(intent.normalized_query):
            return base_query

        anchor = helpers.build_history_anchor(
            riwayat_percakapan,
            max_items=self._cfg.followup_history_turn_limit,
            max_item_chars=self._cfg.followup_history_item_chars,
        )
        if not anchor:
            return base_query

        history_window = helpers.build_recent_history_window(
            riwayat_percakapan,
            max_items=self._cfg.followup_history_turn_limit,
            max_item_chars=self._cfg.followup_history_item_chars,
            max_total_chars=self._cfg.followup_history_total_chars,
        )
        rewritten = await self._llm.rewrite_followup_query(
            query=base_query,
            conversation_history=history_window,
            max_history_chars=self._cfg.followup_rewrite_max_chars,
        )
        rewritten = rewritten.strip()
        topic_keywords = helpers.extract_history_topic_keywords(
            riwayat_percakapan,
            max_items=self._cfg.followup_history_turn_limit,
            max_keywords=4,
        )
        if rewritten and rewritten != base_query:
            if topic_keywords and not any(token in rewritten for token in topic_keywords[:2]):
                rewritten = f"{rewritten} {' '.join(topic_keywords[:2])}".strip()
            return rewritten
        # Hanya append history context jika query memang detected follow-up.
        # Mencegah "topic stickiness" di mana topik baru terkontaminasi keyword lama.
        if helpers.looks_like_followup_query(intent.normalized_query):
            if topic_keywords:
                return (
                    f"{base_query} {' '.join(topic_keywords)} "
                    f"konteks percakapan sebelumnya: {anchor}"
                ).strip()
            return f"{base_query} konteks percakapan sebelumnya: {anchor}".strip()
        return base_query

    async def _refine_retrieval_query_if_needed(
        self,
        pertanyaan: str,
        intent: QueryIntent,
        top_score: float,
        threshold: float,
    ) -> str:
        """
        Meminta LLM memperbaiki query secara instan jika hasil awal buruk.
        Tujuan: Menambah lapisan adaptasi semantic search sebelum sistem benar-benar gagal menjawab.
        """
        if top_score >= threshold or intent.kind == QueryIntentKind.ASK_AYAT_SPESIFIK:
            return intent.retrieval_query
        context_hint = (
            f"kind={intent.kind.value}; "
            f"fields={','.join(intent.requested_metadata_fields) or '-'}; "
            f"surah={','.join(intent.explicit_surahs) or intent.explicit_surah or '-'}"
        )
        refined = await self._llm.refine_search_query(pertanyaan, context_hint=context_hint)
        return refined or intent.retrieval_query

    async def retrieve_chunks(
        self,
        *,
        pertanyaan: str,
        top_k: int,
        riwayat_percakapan,
        intent: QueryIntent,
        threshold: float,
    ) -> tuple[list[RetrievedChunk], float]:
        """
        Orkestrasi utama pencarian dokumen.
        Tujuan: Menjalanakan siklus retrieval awal, evaluasi, eskalasi (jika perlu), dan penyaringan hasil akhir menjadi sekumpulan kandidat ayat.
        """
        # Langkah 1: Resolusi nama surah kontekstual dari log obrolan jika user mengirim query follow-up parsial
        contextual_surah_name = self._resolve_contextual_surah_name(intent, riwayat_percakapan)
        
        # Langkah 2: Bangun query teks pencarian awal dengan memperhitungkan keterkaitan histori interaksi
        retrieval_query = await self._build_history_aware_retrieval_query(
            intent,
            riwayat_percakapan,
            contextual_surah_name=contextual_surah_name,
        )
        
        # Langkah 3: Kumpulkan seluruh kandidat variasi query ekspansi dan hasil penulisan ulang LLM
        candidate_queries = await self._collect_candidate_queries(
            pertanyaan,
            intent,
            retrieval_query,
            riwayat_percakapan,
        )
        
        # Langkah 4: Jalankan pencarian semantik paralel lintang-kueri ke database vektor Qdrant
        raw: list[RetrievedChunk] = []
        for query_text in candidate_queries:
            retrieved = await self._retrieve_with_query(
                query_text,
                top_k,
                intent,
                contextual_surah_name=contextual_surah_name,
            )
            raw = self._merge_chunks_by_key(raw, retrieved)

        # Langkah 5: Gerbang Mitigasi Kegagalan #1 (Zero hits fallback rewrite)
        if not raw:
            refined_query = await self._refine_retrieval_query_if_needed(pertanyaan, intent, 0.0, threshold)
            if refined_query and refined_query != retrieval_query:
                refined_raw = await self._retrieve_with_query(
                    refined_query,
                    top_k,
                    intent,
                    contextual_surah_name=contextual_surah_name,
                )
                raw = self._merge_chunks_by_key(raw, refined_raw)
        if not raw:
            return [], 0.0

        # Langkah 6: Gerbang Mitigasi Kegagalan #2 (Instantly query refinement if top hit below threshold)
        top_score = max(chunk.score for chunk in raw)
        refined_query = await self._refine_retrieval_query_if_needed(pertanyaan, intent, top_score, threshold)
        if refined_query and refined_query != retrieval_query:
            refined_raw = await self._retrieve_with_query(
                refined_query,
                top_k,
                intent,
                contextual_surah_name=contextual_surah_name,
            )
            raw = self._merge_chunks_by_key(raw, refined_raw)
            top_score = max(chunk.score for chunk in raw)

        # Langkah 7: Jalur Ekskalasi Indeks Kemiripan (HNSW ef expansion / Exact search) jika nilai berada di area kritis (borderline)
        if self._needs_retrieval_escalation(intent, top_score, threshold):
            escalated = await self._retrieve_with_query(
                candidate_queries[0],
                top_k,
                intent,
                contextual_surah_name=contextual_surah_name,
                search_hnsw_ef=self._cfg.retrieval_escalation_hnsw_ef or None,
                exact_search=self._cfg.retrieval_escalation_exact,
            )
            raw = self._merge_chunks_by_key(raw, escalated)
            top_score = max(chunk.score for chunk in raw)

        # Langkah 8: Gerbang Mutu Akhir (Quality Gate Fallback Retry) jika terdeteksi penyimpangan topik semantik (semantic drift)
        if self._is_poor_retrieval_quality(raw, top_score, threshold, intent):
            quality_hint = (
                f"mode=quality_gate_retry; kind={intent.kind.value}; "
                f"top_score={top_score:.4f}; threshold={threshold:.4f}; "
                f"surah={intent.explicit_surah or '-'}; "
                f"fields={','.join(intent.requested_metadata_fields) or '-'}"
            )
            retry_query = await self._llm.refine_search_query(pertanyaan, context_hint=quality_hint)
            retry_query = retry_query.strip()
            if retry_query and retry_query not in candidate_queries:
                retry_chunks = await self._retrieve_with_query(
                    retry_query,
                    top_k,
                    intent,
                    contextual_surah_name=contextual_surah_name,
                    search_hnsw_ef=self._cfg.retrieval_escalation_hnsw_ef or None,
                    exact_search=False,
                )
                raw = self._merge_chunks_by_key(raw, retry_chunks)
                top_score = max(chunk.score for chunk in raw) if raw else 0.0

        # Langkah 9: Pascapemrosesan (post-processing) gabungan, dedup, penapisan rentang intent, dan perapian baris berimbang lintas-surah
        chunks = helpers.deduplicate_chunks(raw)
        scoped_chunks = helpers.filter_chunks_by_intent(chunks, intent)
        if scoped_chunks:
            chunks = scoped_chunks
        chunks = helpers.prioritize_history_references_for_followup(chunks, intent, riwayat_percakapan)
        
        # Pengurutan ulang final berdasarkan kombinasi nilai hit pola semantik komposit
        chunks.sort(key=lambda item: self._chunk_focus_rank(item, intent), reverse=True)
        final_chunks = helpers.balance_multi_surah_chunks(chunks, intent, top_k)
        final_score = top_score
        
        # Langkah 10: Jaring pengaman overconfident jika kata kunci utama meleset total dari klaster teks rujukan aktif
        history_sensitive_followup = bool(riwayat_percakapan) and (
            helpers.should_use_history_for_query(intent.normalized_query)
            or helpers.looks_like_followup_query(intent.normalized_query)
        )
        if self._has_focus_keyword_mismatch(final_chunks, intent) and not history_sensitive_followup:
            # Memotong paksa nilai akhir berada di bawah threshold agar hilir (downstream UI) menampilkan rute klarifikasi mid/low confidence
            final_score = min(final_score, max(0.0, threshold - 0.01))
        return final_chunks, final_score