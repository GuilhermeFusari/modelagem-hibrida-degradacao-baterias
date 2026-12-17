"""Baixa o dataset Severson/Attia (124 celulas A123, 3 lotes) de um espelho TFRecord.

Os .mat originais (data.matr.io) nao sao acessiveis daqui e tem ~3 GB por
lote. O repositorio publico dsr-18/long-live-the-battery-dataset guarda um
TFRecord por celula (um registro por ciclo: QD, IR, tempo de descarga, ciclo,
ciclos restantes, Qdlin e Tdlin com 1000 pontos de 3,5 a 2,0 V) gerado dos
.mat originais. Detalhes e diferencas: degrada/io/severson.py.

Uso:  python scripts/download_severson.py [--no-process]
Gera data/raw/severson/**, data/processed/severson.parquet e
data/processed/severson_qdlin.npz (ciclos 10 e 100). ~770 MB.
"""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _dl  # noqa: E402

REPO = "dsr-18/long-live-the-battery-dataset"
COMMIT = "b158885a6cd9d9a0031ccee548c5eeaaaefc4f5e"
BASE_URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/tfrecords"
DEST = _dl.RAW / "severson"

MANIFEST = {
    "scaling_factors.csv": "12826641986fee4dfc7485501654afcbce7b1430819757709490037f54012c7d",
    "secondary_test/b3c0.tfrecord": "6886e3254c0f92eb8e3a6041cacb2c385ac256e89799e2a3ea935ec519e3c2f4",
    "secondary_test/b3c1.tfrecord": "64181371615b27018d777d09e1686a724789ff795a0bacfefebe64e8938a6067",
    "secondary_test/b3c10.tfrecord": "c6edc5b305d10f4b9700d80e5afad11ee586ff3a12af01a4305ccd30817d64b3",
    "secondary_test/b3c11.tfrecord": "43db05cfa48e65ea4a32b40cc5943e445825b0618d6e600bdde2f3f71ce5f5a7",
    "secondary_test/b3c12.tfrecord": "d371aafdebced24b799c98da3b9f130498667d4033ef6af8fa8cc08e9565ed37",
    "secondary_test/b3c13.tfrecord": "02cc32427bb699202f72102ca9c0a732032f8f7e7f4370e235c44fe3c5fd6644",
    "secondary_test/b3c14.tfrecord": "688692f3670981af96e291f692cb80168b007507aeeeb82d4d66f24921cbbb3f",
    "secondary_test/b3c15.tfrecord": "5fb8150b607f525ee8c693db40a9e94287de5268fe7332ea347c9f3f6b3d0e13",
    "secondary_test/b3c16.tfrecord": "f7952e4f18d572672e39f354d1c91b7cf46a6d20368d30e0aed3e3dd20fe9eaa",
    "secondary_test/b3c17.tfrecord": "69725fa5d83d1aecbd69fd166ba604c032034d0ca6f2cb39606d0a14197f7a3d",
    "secondary_test/b3c18.tfrecord": "adef5fcecf9376a060a71916791bf0badeb8747443f92599845ba80029271212",
    "secondary_test/b3c19.tfrecord": "d45aee7010a0e88955f56a3e7bebdb50edb9311f79e274c6562612faf884ac6e",
    "secondary_test/b3c20.tfrecord": "d813bcd0abb40acdeb737160afafd8dff2a04e92575bf6eecd09fb9f0483d31f",
    "secondary_test/b3c21.tfrecord": "0a8b02aef9b433f29d274b0e2343e08e2d720af8d04aa5c525645a9f43900a5f",
    "secondary_test/b3c22.tfrecord": "9af7de36222a2e29a83e48b47ccafac1c60fb513129ca7149ffcb939b416696c",
    "secondary_test/b3c24.tfrecord": "ca2e29087d842162d55b698d0f65a6c4999cdfbc1ceec72bda71692ddda3acf2",
    "secondary_test/b3c25.tfrecord": "b94f05eb0763e9fbd83f493987e1f6a01f34d9f0000a62db89841737ea95d3c4",
    "secondary_test/b3c26.tfrecord": "11858c9cab8d48dfc92bfbf78556445b9b91f059c2845ead3c1a161284f1cff8",
    "secondary_test/b3c27.tfrecord": "7bf916963d3ecdfac575cd70fd0e0a727cec4ec98ca066178a080ae749aa87af",
    "secondary_test/b3c28.tfrecord": "5cae5ffd96295127280b8d821013e2a38fba7a1c1966896cf197f32d9a71829c",
    "secondary_test/b3c29.tfrecord": "b8252f41bf4a881a57c14b6a40e12d398f4f81d9ba3aac546146575a7ca9c0c1",
    "secondary_test/b3c3.tfrecord": "780acefa80b53ef6c2879f3d6344443cbc6255ec090d36d1a6575b8e470ffd2b",
    "secondary_test/b3c30.tfrecord": "7cabfed62138a5d4bb6eee5f62937bfb537e2fa817c0ecaf9430ec114e2ae1f4",
    "secondary_test/b3c31.tfrecord": "e047bf3d82c03dcd356bcf5558f86790fe401c1e59db22c758cd10dd3f13f104",
    "secondary_test/b3c33.tfrecord": "f1e2415bf71a6a3a476cafa3fcb69725c0da44e42679cd51f01f8445144821e9",
    "secondary_test/b3c34.tfrecord": "eff66f435165a9a4ed0a5be8c6a240d44144c5e9b011d3d314279ffb380a95ba",
    "secondary_test/b3c35.tfrecord": "a407704bce48185032f7c725ea9d889b062e808328379dbba3d1a987310a6eb9",
    "secondary_test/b3c36.tfrecord": "612d7c198f7e70d53f6bd541a984a1177d65dfe006d74255ce5697e21748f54f",
    "secondary_test/b3c4.tfrecord": "059b898e88ef7aa639fbe29958e0f67d868dc97ccc37f14c00d38c0642682739",
    "secondary_test/b3c40.tfrecord": "80c457a9356f32d9962afc30fc04ea704615c150f1038ce2287458a3b44fae56",
    "secondary_test/b3c41.tfrecord": "1ba589b77479d602139aee4283fa99d8bac7c76226589332dd709a5591488480",
    "secondary_test/b3c42.tfrecord": "e103064d15bdaa7aedbf9d1110b598299a6d6a5d489b3a36e54b61676455d5b2",
    "secondary_test/b3c43.tfrecord": "2bc2469a6fff2397b67da34930785b05be85da31e79f273a232ca385b8faa49e",
    "secondary_test/b3c44.tfrecord": "23e6806394561e085903035a8d9ecb707af1fc79af9a4a628db11a5d0f3e8761",
    "secondary_test/b3c45.tfrecord": "ca874d00bd345fff8ebd672cee79a49e318f6d5861a64339f9d38c8b3ea185de",
    "secondary_test/b3c5.tfrecord": "afedab36b6163076432b650838477004ab7cc13591622bc75a8992108ffe85e0",
    "secondary_test/b3c6.tfrecord": "85a7fa084e23a91289fb913c6d48432b913842c998b68cac60e4c872f5da7683",
    "secondary_test/b3c7.tfrecord": "5fb170a61882292b82396d0ca661aefb5a4faecb6f142d3801ff97560ee1956a",
    "secondary_test/b3c8.tfrecord": "2285bda4ca0cd1979c5fc0a5466d34beeb4294d62c50862313bd25e3141ff68c",
    "secondary_test/b3c9.tfrecord": "e2f8fbd46fd64db5e93fdc01c57fb614783bea47bdc17cf9d8fcb2b83f5f6e38",
    "test/b1c0.tfrecord": "ae1dd68518357c0bae7cc81e2a2efc97544cbc14eabed301b059d1699d5fc631",
    "test/b1c14.tfrecord": "58ac3be539e35cb33bda24e22fe16b1456e68e78fe6e39cec02360c05bd634d2",
    "test/b1c16.tfrecord": "712c4bdc15536ddf79359a2676b3f5608e59d954e733f16ec68c9746396fd2a8",
    "test/b1c18.tfrecord": "980ac72c8955eccbd6e8657080455dff9cd409b60ac0adf7ba4eb4766f3c5fcf",
    "test/b1c2.tfrecord": "709cf5340d8d40e7fabb7e11dbd287cc4b32fa6d57954c050867169a47c9a56b",
    "test/b1c20.tfrecord": "517b9bad9ecbb4590af511c5afa6c10cc189a7445f39e5e41a87b2bf41ef525d",
    "test/b1c23.tfrecord": "f1b3bf0ff08cc7935ba8ef29409ec95597fc9558204c9101745793842bbb977e",
    "test/b1c25.tfrecord": "50bcb1a89d9f02a4ff6934647e32fdf779e1e14fe824108c2a33dbfce44e3d37",
    "test/b1c27.tfrecord": "57cbfdaa9c82a4ac0f56736ace8bfeaf29bd689aaf6395ffebcd463b207973b7",
    "test/b1c29.tfrecord": "6b44990f325bf36aca51deef897f43aec08d020a96cc286261485715c1add0be",
    "test/b1c31.tfrecord": "7a2c296c2fa70ed1b59938374f0472d0d7c74332d31d12a4d5ffd52252c1c9eb",
    "test/b1c33.tfrecord": "6e1c83697cc13e4c23343cf81fd9d7854fe34015e4c45e4c4dd9ae9191c69c78",
    "test/b1c35.tfrecord": "fc41849da2cd0979a770132ff866ebd56789d6f315ccc98ae6f9b9175ecdba88",
    "test/b1c37.tfrecord": "71d17df5f08e88ca19f9ec089068bd9f076583c700650440dbab59ef16a43e38",
    "test/b1c39.tfrecord": "2f76718b9b662eccc7335dabb48778ab14854821733618d85b33f5521f04f6e9",
    "test/b1c4.tfrecord": "371167979cc41e86016cbcd16a44d35b860dbbc28e3e16220aea8df010d3cdb8",
    "test/b1c41.tfrecord": "8be1a498add1e23cf44fc817191845fb9a57e116c303be5314d45edc0f486083",
    "test/b1c43.tfrecord": "91de3218c268b816d1128811367f9389ba1bc0e00b66df285cd07f6ac2b27032",
    "test/b1c45.tfrecord": "ca9b35380e7c4875adbf312ff984cf83b96feee79614c7955333ac74edb6f29d",
    "test/b1c6.tfrecord": "edea0bff3b945919b3332bae1dc2e088854cdc0f4d8a24f7bb68daf012bf9ef3",
    "test/b1c9.tfrecord": "100ac4444ca70c67fb0d0f9ad65f447e02b3bc80455e1cbf82152f01012d3dc2",
    "test/b2c1.tfrecord": "e5c815a4c79fe996d19fe4cb7028bc241707f9012e0c944c039207c3d95be871",
    "test/b2c10.tfrecord": "a01077403b77fc1a69c1979b02eadf6bd92d2a48c28c25d2892cbc5f1bbe409e",
    "test/b2c12.tfrecord": "71b3aee6f38d17d00928dcf7c1ebcb99d0d699d5010e95b53d6a6325c0b9f81a",
    "test/b2c14.tfrecord": "2cc8b3ce7b6045d4236b18979a9a95cfd8966147b9c8118dd26d79e367fff0c5",
    "test/b2c18.tfrecord": "ed195b32fc393b74a23bfe815359096a8200205e4d7b0467edca3394a59fbba3",
    "test/b2c20.tfrecord": "9b21d573e7c555a91cd946985e443f5e06645662c1948a313fccfadf34421514",
    "test/b2c22.tfrecord": "b237ab8a34a07e63caa02309ca8f2e7e66bdd19763991b85c45b7747e3cee4fa",
    "test/b2c24.tfrecord": "13d49ff800109758681264c6973e79eb1a35cf0a8cf5d61f19d868d23954d743",
    "test/b2c26.tfrecord": "86abd461defeaca4dbd7b24a38d28a778ef15efe44ccde3772c415071c9a9cf5",
    "test/b2c28.tfrecord": "8f57a210023568845405ad20d6633ccf6431170f3840cfe9c95b06749d290dd1",
    "test/b2c3.tfrecord": "934fb9343b14f25b32b9cd17ff330f27267d8788297a997330e98b12167aac5c",
    "test/b2c30.tfrecord": "73033793c4fb60b403fc51b31d2a7269aeecfdd540758894af99768d23941b1b",
    "test/b2c32.tfrecord": "9f2e886dc727d210aedae60924b9997746a2c4c974f8f44141ca2584e529ce81",
    "test/b2c34.tfrecord": "d1ef32035d40ac5837a10c601a1fd3834fec2848b0a8ffadb6e1d019fec5263a",
    "test/b2c36.tfrecord": "a65388659b33538fea89f50a5b951f3321cfcdd9cb872eba2730d0c6c1333cfc",
    "test/b2c38.tfrecord": "c08e61d5cde342d56aef27bb4692ba3f9b5fb9e54adcf28ae8239dec0338586c",
    "test/b2c40.tfrecord": "6740b936160dd94d7212ad792f94505ff818493b68a6ccd28aa500bd054338cb",
    "test/b2c42.tfrecord": "1659999ee9fee49d8593b86decc3b9629c59c5f969a91025cb239c170f04ada1",
    "test/b2c44.tfrecord": "b9f564918f63f62d4da01037702206e558d5b094ec2ae124505d5ffade529479",
    "test/b2c46.tfrecord": "07228bc38128af2704e8c24e68bdb6fd958914770ab491c927073d95aa90bdc8",
    "test/b2c47.tfrecord": "3dac0d5dbe97a04907c83a563d987e752efc0f33f426e5829d69287bd4852623",
    "test/b2c5.tfrecord": "d4be07086cd269c6991723b5f67bd8332c7de14887788b64f23aefeb792077da",
    "train/b1c1.tfrecord": "73aeccb4c1305bd8fdc1ad64572ef0d2a3288d1c5c7f5aefeee65a42644df5e2",
    "train/b1c11.tfrecord": "7c85f64dff3b8181e23410897ab6479df94c70631110ed437c5256b3d03e3c7e",
    "train/b1c15.tfrecord": "3e9f67ff5b0bbeeaf0092efc1da2ed9cd7f9a21da8b07e3f8f62c4685f6e798f",
    "train/b1c17.tfrecord": "5bace7e6ed3a076fb9f2ca603d008f9591e5d6a9ea25a0e5c750d251c674820e",
    "train/b1c19.tfrecord": "d73d8bdfa83858ad639673b40ab3de0961fef5cb26e44ee0d6cf95f472aab1d2",
    "train/b1c21.tfrecord": "9b24669d101faaa65a6d423462f88e8f6ed1d33466d73d97fcd05e03e0ea3701",
    "train/b1c24.tfrecord": "5dca9687f7ccf4ec31260008d144bd3d0ffafc6218c3b556966d9a53456ff129",
    "train/b1c26.tfrecord": "38ffafb0910ca86e44eb9374860d11afa0202d575886716c08bbf36af4720d9a",
    "train/b1c28.tfrecord": "44eadf5a141f84c1b8cc73ace110dc50c24ad5afb29db4e17a7fc07b22379d78",
    "train/b1c3.tfrecord": "a974dbf0dd38e1cf56609329cc75a5f0d5399a7e3c61b28729a879af840f5c50",
    "train/b1c30.tfrecord": "f71bfbf9f41e5cf9aeff39fdb67d22340220f0905860670df181b487a1b5f330",
    "train/b1c32.tfrecord": "d6e4b19a0dbbf4e1a653f14fca912f8dbaef4e7711a7c0555ceb006e7c8e6a64",
    "train/b1c34.tfrecord": "23575972e8a9ff4ce5de4682ab0dbcd5c45cc54da93ed92e30e34e79f6e2fbc0",
    "train/b1c36.tfrecord": "8d2ddc8c88520cfa96f7d147baf7398b217391205f323e121df2946677aef82f",
    "train/b1c38.tfrecord": "689708251027b4ea8a63135bcee490a06b07a21a5d508c2a55bc88c797f236e3",
    "train/b1c40.tfrecord": "ca291176b0ce0f80c6ac1faba7d4db6d37c23ce2ffad731c06303e0234da7a20",
    "train/b1c42.tfrecord": "63c1bd38a397749e082c615c305e3d8818147deb45c51d960b7ecaf1e9bf5470",
    "train/b1c44.tfrecord": "a0b512aac6622212e99a8f33799d232c614d6938682135c97cdf86f3a27b3fe0",
    "train/b1c5.tfrecord": "e3c2ebd79022753bc78d006be84bb63a2fdd083725c2cc3b4aa30176702a2fad",
    "train/b1c7.tfrecord": "ef4913e6229b296f0eabd45316ae0a5ca7fc1e00977bfba52c8b3d77f007c471",
    "train/b2c0.tfrecord": "b43dd829faebd1e8f1dc7ce8a22200ed0a891fe584b518955eaa39d3599e5d81",
    "train/b2c11.tfrecord": "010410c3e738434b2e124aab781de51c027561d17fc27777d2e86b92190b1f63",
    "train/b2c13.tfrecord": "5d95023a96ad870d632f41926e22c4da01ff6caee97d5dbc41ee05ddc8b2bb3f",
    "train/b2c17.tfrecord": "2b546ea88edb5f9b77a80554c12709d01171bd7d31a2653a42f3f0c446ac2024",
    "train/b2c19.tfrecord": "626dbaf13e23ac4aecc6f81dc4194590c50b54576b1712a0e41c7ebbaf3f752d",
    "train/b2c2.tfrecord": "ee67bf797da7f2c9eb8769dc9a6d407777c5f3cd1f391129bd3f436472a656bc",
    "train/b2c21.tfrecord": "90b5b67db6eded0428badd4c44951f8048a10246f651481a7e66853718fcb077",
    "train/b2c23.tfrecord": "992f16c995c276da42c55d3d509ecdc653a220fdda17eab5df43089415ddd9c1",
    "train/b2c25.tfrecord": "5c81785101dceb74e94edb5f9c2426f251f91a2a02c73d6d30f5c1ce3edc6f8a",
    "train/b2c27.tfrecord": "ec02e50bbef15d42de333983f28fcb61720169d5b006cd0ded2720cd3eaf6225",
    "train/b2c29.tfrecord": "48786cc52d082814da7d2ba4e9d06ff7e12a02174af4c5024ee33ad5a728fab6",
    "train/b2c31.tfrecord": "52aae7dade630b53d77b7f1547774fb1421685d8ec68da79cffe9d85f752e49e",
    "train/b2c33.tfrecord": "b17b648992ca459746bc850c9d6186ff448fb85876d057e6d2006ada5a2c6e43",
    "train/b2c35.tfrecord": "03d3c53599388bc50f5f1e560d4dfbffaf27eeee7d416c8591853f3fecd6c255",
    "train/b2c37.tfrecord": "16e0597feb84f9bf88f05016ce70722fdb5c9e1202e81e720dde5357c4e7de60",
    "train/b2c39.tfrecord": "7914c10866e25d4d48f2d5927b989566327b4ad128d181241cddb5330b8d7942",
    "train/b2c4.tfrecord": "0f61b305b87393f8cc626aac79c09abe1312db257e302be3810f3fb002d743d3",
    "train/b2c41.tfrecord": "1aeeedc48eb985ecc3ea56228659b7bdc8a15db32adc09762c649b22cc3f7fe3",
    "train/b2c43.tfrecord": "7cc09973a3ad627627d771174d04aabd10fd56abfeb73b82b64de557393c4f49",
    "train/b2c45.tfrecord": "590beb9630e3e3a04f14a824aeb27d9a2981045096e1a2c43dc98055410eeb22",
    "train/b2c6.tfrecord": "18ae23f3c116aba31f9ecd887b2cedd12efbd7299cd599414c76c25769e477f9",
}


def main(argv: list[str]) -> None:
    def get(item):
        rel, digest = item
        _dl.fetch(f"{BASE_URL}/{rel}", DEST / rel, digest)

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(get, MANIFEST.items()))
    if "--no-process" in argv:
        return
    sys.path.insert(0, str(_dl.ROOT))
    import numpy as np

    from degrada.io.severson import load_severson, load_severson_qdlin

    out_dir = _dl.ROOT / "data" / "processed"
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_severson(DEST)
    df.to_parquet(out_dir / "severson.parquet", index=False)
    print(f"severson.parquet: {len(df)} linhas, {df.cell_id.nunique()} celulas")
    q = load_severson_qdlin(DEST, cycles=(10, 100))
    np.savez_compressed(out_dir / "severson_qdlin.npz", **q)
    print(f"severson_qdlin.npz: qdlin_Ah {q['qdlin_Ah'].shape}")


if __name__ == "__main__":
    main(sys.argv[1:])
