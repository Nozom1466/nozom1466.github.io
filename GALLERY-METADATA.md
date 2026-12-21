# Gallery 分类规则

每张照片使用四个分类字段，不再使用自由文本 tags。图片地址和排序不变。2026-11-01 按用户要求删除全部照片标题/说明，并关闭展廊的图注和悬停文字；以后上传不再导入这些文字。下方历史记录中的标题仅用于核对原照片，不再展示。

- subject：必填，且只选一个：architecture、landscape、animal、documentary、portrait、still-life、experimental。
- locations：优先使用城市名称列表，例如 ["上海"]；可以多个。无可靠资料时为 []，不根据国家、公园或时区猜测城市。用户明确指定的地点可直接使用：2026-11-01 用户确认本批 8 张均为黄石，记录为 ["黄石公园"]。
- color：可选一个主色，固定为 red、orange、yellow、green、blue、black、white。没有明确主色则为 ""，不强行将粉色归为红色。
- year：拍摄年份字符串，例如 "2025"。优先使用 EXIF DateTimeOriginal / XMP DateCreated，不使用导出日期。缺失或可疑值暂填 ""。

主题和颜色的唯一词表为 data/gallery_taxonomy.json；Hugo 构建会拒绝词表以外的值。界面从同一词表生成。人文类使用 Documentary，包括街头生活、人物与环境的关系；Portrait 专指人像。Landscape 包括天空、星空与自然场景；Experimental 包括抽象、反射及形式实验。

分类参考：[Adobe 摄影类型](https://www.adobe.com/creativecloud/photography/type.html)。这是本站精简词表，不是唯一的摄影分类标准。

## 本次迁移依据及待补信息

共 22 张。逐张查看画面，并读取 OneDrive 原图及图床文件的 EXIF/XMP。18 张年份来自元数据，另外 4 张由用户确认，现已全部填写。城市由现有标题和已知地点标签规范化：同济/嘉定 → 上海，瘦西湖 → 扬州，武侯祠 → 成都，pittsburgh → 匹兹堡。原图均未找到可用 GPS 或 City 字段。

2026-10-30，用户按截图从左到右确认以下年份；用户确认优先于缺失或错误的 EXIF：

- 嘉定图书馆顶层：2024（原 EXIF 为 2000-08-29）。
- 黄石公园银河：2026（原文件没有拍摄日期）。
- 从樱花树走向河岸旁：2024（原 EXIF 为 2000-08-29）。
- 大一暑假的月牙：2022（原文件没有拍摄日期）。

以下 11 张城市保留为空：冬天温暖的背影、描金的大地、向天空宣誓主权！、又是大雪、线条、京阪电车、车站、月亮、月亮月亮、失真、黄石公园银河。黄石是公园，不虚构所属城市。日本相关照片未凭线路、国家或时区猜测城市。

嘉定樱花为粉色，不在当前七色词表中，颜色留空。其余颜色结合原标签及画面重新标注。

## 筛选与检查

四维筛选取交集；地点列表中任一城市匹配即可。空字段有单独的“待补/未标”选项。支持重置、网址分享、刷新、前进后退；大图关闭后保留筛选条件。

本地构建到 .gallery-preview 后，运行 node scripts/test-gallery.mjs，验证筛选逻辑及照片数量。也可通过首个参数指定构建后的 gallery/index.html 路径；数量与源文件自动核对。

## 2026-10-31 新增

从 OneDrive 的 Blog Inbox/Gallery 添加两张原图，共 24 张；通过 PicGo 上传，未再次压缩。

- DSC_6434.jpg：XMP 标题“银河”，主题 landscape，颜色 black，城市留空。EXIF 为 2025-01-01 08:00:05，疑似初始时间；用户确认实际拍摄年份为 2026，以用户确认为准。
- DSC_8005.jpg：XMP 标题“日照金山”，主题 landscape，颜色 blue，城市留空。EXIF 拍摄时间为 2026-10-14，年份 2026。

## 2026-11-01 新增

从 OneDrive 的 Blog Inbox/Gallery 添加 5 张原图，共 29 张，经 PicGo 上传，未额外压缩。均无标题、说明、城市和 GPS 元数据，标题与城市留空。年份取 EXIF DateTimeOriginal，与 XMP 拍摄时间一致；不使用 2026-11-01 的导出时间。主题、颜色根据画面填写：

- DSC_4091.JPG：雪地红衣行人，documentary / red，拍摄时间 2025-12-15，年份 2025。
- DSC_8869.JPG：雾中持三脚架的人像，portrait，画面偏灰紫，颜色留空，拍摄时间 2026-10-14。
- DSC_8911.JPG：树枝上的黑色鸟，animal / green，拍摄时间 2026-10-14。颜色按用户确认改为绿色。
- DSC_9405.JPG：暮色中的三人剪影，documentary / black，拍摄时间 2026-10-15。
- DSCF4067.JPG：雪山与水面倒影，landscape / blue，拍摄时间 2026-10-15。

## 2026-11-01 第二批新增

从 OneDrive 的 Blog Inbox/Gallery 添加 8 张原图，共 37 张。通过 PicGo 上传，未额外压缩，逐张核对图床文件与本地原图的 SHA-256 完全一致。年份均取 EXIF/XMP 拍摄时间 2026-10-14，城市/GPS 元数据缺失；用户确认本批均为黄石，地点统一为“黄石公园”。不添加标题或说明，主题与颜色按画面填写：

- DSC_8321.JPG：landscape / yellow。
- DSC_8484.JPG：landscape / blue。
- DSC_8515.JPG：landscape / blue。
- DSC_8521.JPG：landscape / blue。
- DSC_8690.JPG：animal / blue。
- DSC_8815.JPG：animal / blue。
- DSC_8865.JPG：experimental，颜色留空。
- DSC_8983.JPG：documentary / yellow。

## 2026-11-02 新增

从 OneDrive 的 Blog Inbox/Gallery 添加 9 张照片，共 46 张。通过 PicGo 上传，逐张验证图床文件和本地文件 SHA-256 一致，未再次压缩。用户确认本批地点均为“黄石公园”；不添加标题、说明或手填尺寸。

- DSC_7833.JPG：斜穿画面的银河，landscape / black；EXIF 为 2025-01-01 08:00:35，疑似相机初始时间，年份暂留空。
- DSC_7854.JPG：云缝中的星空，landscape，颜色留空；EXIF 为 2025-01-01 08:00:33，年份暂留空。
- DSC_9122.jpg：星空下的树，landscape / blue，2026。
- DSC_9139.jpg：星空下的汽车，documentary / orange，2026。
- DSC_9165.JPG：河边野牛，animal / blue，2026。
- DSC_9223.JPG：山前草地与木堆，landscape / blue，2026。
- DSC_9270.JPG：瀑布前戴帽子的人像，portrait / black，2026。
- DSC_9275.JPG：瀑布与树林，landscape / green，2026。
- MilkyWay_24frames_v3_银河色彩增强-1.jpg：星空下被照亮的树，landscape / blue，2026；画面不同于原有银河照片，作为新照片添加。

以上有明确年份的 7 张均采用 EXIF DateTimeOriginal（2026-10-15）。DSC_7854、DSC_9223、DSC_9270、DSC_9275 的带“ 1”文件与对应文件 SHA-256 相同，跳过重复副本，保留本地文件。IMG_5700.jpg（秋树下行人）按用户要求排除，不发布，本地文件已移到回收站，可恢复。该图在用户提出排除前已上传 COS，但没有加入正式网站，COS 副本未删除。

## 2026-11-15 新增

从 OneDrive 的 Blog Inbox/Gallery 添加 2 张照片，共 48 张。用户确认两张均拍于黄石公园；年份取 EXIF/XMP 拍摄时间 2026-10-15。通过 PicGo 原样上传，下载图床文件并逐张比对 SHA-256，与本地文件完全一致。继续不添加标题或说明。

- DSC_9241.jpg：阳光照亮的尖形岩石，landscape / yellow，1345×2048，1,193,455 字节。
- DSC_9333.jpg：岩石上的松鼠，animal / green，2048×1493，876,110 字节。

DSC_9275 2.jpg 为已有瀑布照片的新导出版本（1365×2048），拍摄时间与 DSC_9275.JPG 相同。按用户确认，保留网站现有 4032×6048 高清版本，不重复上传、不替换，OneDrive 文件保持原样。

## 2026-11-26 新增

从 OneDrive 的 Blog Inbox/Gallery 添加 2 张晚霞下的人物侧影，共 50 张。年份取 EXIF DateTimeOriginal / XMP DateCreated（2026-11-22）；地点尚未确认，暂留空。不添加标题或说明，OneDrive 文件保持原样。

- IMG_5990.JPG：金灰色晚霞下的人物剪影，documentary / yellow，3834×2258，1,274,339 字节，拍摄时间 16:53:11。
- IMG_6014.JPG：红金色晚霞、人物与摩托车，documentary / orange，3920×2240，2,100,545 字节，拍摄时间 17:00:19。

通过 PicGo 上传。HTTP 请求等待超时后，上传仍继续完成；逐张下载 COS 文件并与本地文件比较 SHA-256，确认完全一致，未再次压缩。继续跳过 DSC_9275 2.jpg 和此前已核对的重复文件。本地 Hugo 构建、50 张照片的 Gallery 筛选测试及导航测试通过。

## 2026-12-20 新增

从 OneDrive 的 Blog Inbox/Gallery 添加 7 张照片，共 57 张。按用户确认，前六张为悉尼，水边作画一张为香港。拍摄日期取 EXIF / XMP。通过 PicGo 上传，逐张下载 COS 文件并核对 SHA-256，均与 OneDrive 原图一致。展廊不添加标题或说明。

- IMG_6429.jpg：悉尼歌剧院夜景，12 月 8 日，architecture / black。
- IMG_6430.jpg：港湾灯光与渡轮，12 月 8 日，experimental / blue。
- IMG_6481.jpg：黑白海鸥，12 月 8 日，animal / black。
- IMG_6558.jpg：栏杆旁的人与光影，12 月 9 日，documentary / yellow。
- IMG_6585.jpg：堆叠的纸张与推车，12 月 10 日，documentary / white。
- IMG_6593.jpg：玻璃幕墙与天空，12 月 10 日，architecture / blue。
- IMG_6834.jpg：香港水边作画的人，12 月 14 日，documentary / yellow。

## 2026-12-21 新增

从 OneDrive 的 Blog Inbox/Gallery 添加 2 张照片，共 59 张。两张的 EXIF 与 XMP 拍摄日期均为 2025-01-26，用户确认均拍于宇治。通过 PicGo 上传后逐张下载 COS 文件，SHA-256 与 OneDrive 原图一致。不添加标题或说明。

- IMG_6700-2.jpg：夕阳下的街道和行人，documentary / orange，3774×3774。与 IMG_6700.JPG 拍摄时间和画面相同，选用较新的高清调色版，2048×2048 版本保留在 OneDrive，不重复上传。
- IMG_6747.JPG：窗台上的铃和小摆件，still-life / black，2048×1363。

## 2026-12-21 第二批新增

从 OneDrive 的 Blog Inbox/Gallery 添加 DSC_7611.jpg（车窗外的雪山与公路），共 60 张。分类为 landscape / blue。EXIF 和 XMP 的拍摄时间为 2025-01-01 08:01:22，疑似相机初始时间，年份和地点暂留空。通过 PicGo 上传原图（6048×3327，8,592,776 字节），下载 COS 文件后核对 SHA-256，与 OneDrive 文件一致。
