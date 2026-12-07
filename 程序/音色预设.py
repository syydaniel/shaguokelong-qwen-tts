"""第 6 步的音色预设。想自己调，就改这里的数字，保存后重新打开网页。

每个预设三段处理：
  af    ffmpeg 滤镜：均衡（哪个频率加减几分贝）、压缩、去齿音、轻微饱和、高频激励
  rev   人工混响：rt60 = 尾巴多长（秒），predelay = 隔多久才出现回声，damp = 尾巴有多暗
  wet   混响混进去多少（0.1 很淡，0.3 很明显）
  noise 垫一层很轻的底噪，像老录音（相对人声的分贝，越负越轻）
最后统一做限幅和响度 -16 LUFS（B 站、视频号常用的响度）。全部不改音高、不拉伸。

常用的几个旋钮：
  lowshelf=f=130:g=4.5   130 Hz 以下整体加 4.5 dB：胸腔共鸣，声音更厚、更「磁」
  equalizer=f=380:…:g=-2.5   380 Hz 减一点：去掉闷、去掉「鼻子堵住」的感觉
  equalizer=f=2800:…:g=1.5   2.8 kHz 加一点：字更清楚
  highshelf=f=8000:g=1.5     8 kHz 以上加一点：更亮、更「有空气」
  deesser=i=0.45             压「嘶」「咝」这类齿音
  acompressor=…ratio=3.5     压缩：大小声更平，听着更贴耳
"""

PRESETS = {
    "00_原样": dict(
        label="原样",
        desc="不做任何音色处理，只把音量调到标准响度。拿来和其他版本对比。",
        af="anull",
    ),
    "01_磁性加强": dict(
        label="磁性加强",
        desc="更厚、更有颗粒：低频 +4.5 dB，去一点闷，轻微饱和和高频激励，很短的小房间感。作者自己在用的就是这一版。",
        af="highpass=f=65,lowshelf=f=130:g=4.5:w=0.7,equalizer=f=380:t=q:w=1.2:g=-2.5,equalizer=f=2800:t=q:w=1.1:g=1.5,"
           "deesser=i=0.45,acompressor=threshold=-24dB:ratio=3.5:attack=6:release=150:makeup=3,"
           "asoftclip=type=tanh:threshold=0.7:output=1.1,aexciter=amount=1.2:drive=4:blend=0:freq=3500",
        rev=dict(rt60=.35, predelay=.008, damp=7000), wet=.12,
    ),
    "02_深夜电台": dict(
        label="深夜电台",
        desc="近讲、贴脸、干：低中频加厚，压缩更重，不加混响。适合私人独白。",
        af="highpass=f=85,lowshelf=f=180:g=4:w=0.8,equalizer=f=500:t=q:w=1:g=-2,equalizer=f=2500:t=q:w=1:g=2.5,lowpass=f=11000,"
           "deesser=i=0.5,acompressor=threshold=-26dB:ratio=4.5:attack=3:release=90:makeup=4,asoftclip=type=atan:threshold=0.6:output=1.15",
    ),
    "03_纪录片旁白": dict(
        label="纪录片旁白",
        desc="干净，带一点空间：均衡克制，1.4 秒混响但混得很淡。全片的稳妥选择。",
        af="highpass=f=60,lowshelf=f=150:g=2.5:w=0.7,equalizer=f=350:t=q:w=1.2:g=-1.5,equalizer=f=4000:t=q:w=1:g=1.5,"
           "deesser=i=0.4,acompressor=threshold=-22dB:ratio=2.5:attack=10:release=180:makeup=2",
        rev=dict(rt60=1.4, predelay=.025, damp=6500, width=1.0), wet=.26,
    ),
    "04_回忆滤镜": dict(
        label="回忆滤镜",
        desc="像老录音、隔着时间：只留 180 Hz 到 7 kHz，中频凸出，加一层很轻的底噪。适合开头、闪回。",
        af="highpass=f=180,lowpass=f=7000,equalizer=f=1200:t=q:w=0.9:g=2.5,equalizer=f=250:t=q:w=1:g=1.5,"
           "acompressor=threshold=-24dB:ratio=3:attack=10:release=160:makeup=3,asoftclip=type=tanh:threshold=0.55:output=1.2",
        rev=dict(rt60=.55, predelay=.012, damp=4500), wet=.18, noise=-34,
    ),
    "05_空旷": dict(
        label="空旷",
        desc="远、冷、开阔：2.8 秒长混响，尾巴偏暗。适合风景、雪地这类大场面。",
        af="highpass=f=60,lowshelf=f=140:g=3:w=0.7,equalizer=f=380:t=q:w=1.2:g=-1.5,equalizer=f=3200:t=q:w=1:g=1.2,"
           "deesser=i=0.45,acompressor=threshold=-22dB:ratio=3:attack=8:release=160:makeup=2",
        rev=dict(rt60=2.8, predelay=.06, damp=5000, width=1.3, er=False), wet=.36,
    ),
    "06_贴耳私语": dict(
        label="贴耳私语",
        desc="很近、很轻、很软：近讲低频，高频加一点「空气」，压缩重，不加混响。",
        af="highpass=f=55,lowshelf=f=110:g=4:w=0.8,equalizer=f=420:t=q:w=1:g=-1.5,highshelf=f=7500:g=2.5,"
           "deesser=i=0.6,acompressor=threshold=-28dB:ratio=4:attack=15:release=220:makeup=5",
    ),
    "08_温柔明亮": dict(
        label="温柔明亮",
        desc="轻、亮、暖：低频收一点，3 kHz 和高频提亮，1 秒混响。适合惊喜、轻松的段落。",
        af="highpass=f=90,lowshelf=f=160:g=1:w=0.7,equalizer=f=300:t=q:w=1:g=-2,equalizer=f=3000:t=q:w=1:g=2.5,highshelf=f=8000:g=1.5,"
           "deesser=i=0.5,acompressor=threshold=-22dB:ratio=2.5:attack=10:release=150:makeup=2,aexciter=amount=1.5:drive=6:blend=0:freq=3000",
        rev=dict(rt60=1.0, predelay=.02, damp=8000), wet=.16,
    ),
}

PRESETS["09_净化"] = dict(
    label="净化（去低频去高频）",
    desc="只做清理：切掉 90 Hz 以下的嗡声和 11 kHz 以上的嘶声，压一点 6.5 kHz 附近的刺耳频段，减少电流声和电音感。音色基本不变。",
    af="highpass=f=90,lowpass=f=11000,equalizer=f=6500:t=q:w=1.5:g=-2.5,equalizer=f=250:t=q:w=1:g=-1,"
       "deesser=i=0.5,acompressor=threshold=-22dB:ratio=2:attack=10:release=150:makeup=1.5",
)
PRESETS["10_更暖"] = dict(
    label="更暖",
    desc="比「磁性加强」再暖一档：低频 +6 dB，高频收一点，混响稍长。声音更厚、更近，适合讲故事、温和的段落。",
    af="highpass=f=60,lowshelf=f=150:g=6:w=0.7,equalizer=f=400:t=q:w=1.2:g=-2,equalizer=f=2800:t=q:w=1.1:g=0.5,highshelf=f=7000:g=-2,"
       "deesser=i=0.5,acompressor=threshold=-24dB:ratio=3:attack=8:release=160:makeup=3,asoftclip=type=tanh:threshold=0.7:output=1.1",
    rev=dict(rt60=.5, predelay=.01, damp=5500), wet=.14,
)

# 第二轮「更暖 / 更亮」时沿着这条线挪：从亮到暖
WARMTH = ["08_温柔明亮", "09_净化", "01_磁性加强", "10_更暖"]

# 最后一步：限幅 + 响度统一
FINAL = "alimiter=limit=0.9:attack=5:release=60:level=disabled,loudnorm=I=-16:TP=-1.5:LRA=9"
