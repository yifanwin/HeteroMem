"""Editable slide deck for the frozen v2 experiment. Run after figures.py."""
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.xmlchemy import OxmlElement
from pptx.util import Inches, Pt

BASE = Path(__file__).resolve().parents[1] / "reports/delivery/v2"
P = Presentation()
P.slide_width, P.slide_height = Inches(13.333), Inches(7.5)
P.core_properties.title = "HeteroMem | 密室中的共享记忆与专家调度"
INK, MUTE, GREEN, WHITE = "142F40", "526B77", "00796F", "FFFFFF"
RUST, SOFT, ICE, GOLD = "B94F27", "E7F4F1", "F1F5F7", "FFD584"
DARK, MINT = "102D3D", "74E0C6"
rgb = RGBColor.from_string


def rect(s, x, y, w, h, fill, kind=MSO_SHAPE.RECTANGLE):
    obj = s.shapes.add_shape(kind, Inches(x), Inches(y), Inches(w), Inches(h))
    obj.fill.solid()
    obj.fill.fore_color.rgb = rgb(fill)
    obj.line.fill.background()
    obj.shadow.inherit = False
    return obj


def text(s, x, y, w, h, msg, size=18, color=INK, bold=False, align="left"):
    frame = s.shapes.add_textbox(*[Inches(a) for a in (x, y, w, h)]).text_frame
    frame.clear()
    frame.word_wrap = True
    frame.vertical_anchor = MSO_ANCHOR.MIDDLE
    frame.margin_left = frame.margin_right = frame.margin_top = frame.margin_bottom = 0
    for i, line in enumerate(msg.split("\n")):
        p = frame.add_paragraph() if i else frame.paragraphs[0]
        p.alignment = {"left": PP_ALIGN.LEFT, "center": PP_ALIGN.CENTER, "right": PP_ALIGN.RIGHT}[align]
        p.space_after = p.space_before = Pt(0)
        p.line_spacing = 1.12
        r = p.add_run()
        r.text = line
        r.font.name = "Noto Sans CJK SC"
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.color.rgb = rgb(color)
        ea = OxmlElement("a:ea")
        ea.set("typeface", "Noto Sans CJK SC")
        r._r.get_or_add_rPr().append(ea)


def page(section, title, notes, dark=False):
    s = P.slides.add_slide(P.slide_layouts[6])
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(DARK if dark else WHITE)
    i = len(P.slides)
    accent = MINT if dark else GREEN
    text(s,.65,.26,10,.3, f"HETERO / MEM   V2     {i:02}    /    {section}",12,accent,True)
    text(s,.62,.74,12.1,.72,title,30,WHITE if dark else INK,True)
    rect(s,.65,7.01,12.02,.012,"385767" if dark else "DAE5E8")
    text(s,.65,7.08,11,.24,"高级人工智能    ·    AgentEscapeBench 多智能体改造    /    2026.12",10,
         "AED1D5" if dark else MUTE)
    text(s,11.7,7.08,.96,.24,f"{i:02}   /   12",10,accent,True,"right")
    s.notes_slide.notes_text_frame.text = notes
    return s


def banner(s, msg, y=6.02):
    rect(s,.65,y,12.02,.73,SOFT)
    rect(s,.65,y,.07,.73,GREEN)
    text(s,.92,y,11.5,.73,msg,17,GREEN,True)


def line(s, y, label, body, color=GREEN, w=2.3):
    text(s,.68,y,w,.56,label,18,color,True)
    text(s,.78+w,y,11.7-w,.56,body,17)
    rect(s,.66,y+.71,11.98,.012,"DCE7EA")


def card(s,x,y,w,tag,title,body):
    rect(s,x,y,w,2.63,ICE)
    rect(s,x,y,w,.055,GREEN)
    text(s,x+.23,y+.23,w-.4,.34,tag,13,GREEN,True)
    text(s,x+.23,y+.75,w-.43,.55,title,21,INK,True)
    text(s,x+.23,y+1.45,w-.42,.92,body,15,MUTE)


s=page("课程项目","多智能体协作密室逃脱",
"20 秒。想象一台扫描仪明确说参数正确，却返回 false。你会把它当作失败，还是把这个字符串原样交给下一台设备？我们用这个问题研究小模型如何交接证据，以及什么时候让大模型介入。",True)
text(s,.59,1.72,11,.99,"HeteroMem",57,MINT,True)
text(s,.65,3.07,12,1.36,"线索如何传给下一位？\n什么时候值得请大模型复核？",34,WHITE,True)
for i,(n,label) in enumerate([("12","个正式关卡"),("180","局配对评测"),("2","种模型规模")]):
    x=.68+3.12*i
    text(s,x,5.04,1.65,.72,n,34,GOLD,True)
    text(s,x,5.9,2.9,.44,label,16,WHITE)
text(s,9.3,5.18,3.2,.8,"组员  ______________\n班级  ______________",14,"BED2D9")

s=page("协作任务","后面用到的值，可能来自十几步以前",
"35 秒。开发关里，A 压缩数据，B 把压缩串送入混合器，C 要等另一条支线解锁后才能使用混合串。两段都长 118 个字符。我们给三个角色不同区域的权限，只发布已经取得的证据。这里列出的都是混合组第零种排列的真实事件，可以打开配套网页逐步看。")
for i,items in enumerate([("A 区    /    E5","压缩器","取得 118 字符的原值\n发布 E5.hex"),
                          ("B 区    /    E6","混合器","引用 E5.hex 与公开初值\n发布 E6.hex"),
                          ("C 区    /    E19","生物识别容器","取回先前的 E6.hex\n开锁后继续调查")]):
    card(s,.65+i*4.13,1.91,3.75,*items)
    if i<2:text(s,4.4+i*4.13,2.78,.39,.65,"→",20,GREEN,True,"center")
text(s,.7,4.83,11.9,.57,"E7 到 E18 期间，队伍在另一条终端支线上多次试错。E24 提交成功。",18)
banner(s,"开发关 091c541b 单独演示。正式评测使用另外 12 关。")

s=page("记忆管理","环境确实返回了值，它的用途仍需验证",
"35 秒。原生工具允许参数不对却给出输出，混合组有 249 次拿到这类非空结果。我们把原值、用途、临时上下文分开。环境明确否定了某个用途，就撤销这个绑定，把依赖它的判断标为待查。没有具体归因时只排除失败组合。真实回合没触发连锁撤销，因此这部分只能报告测试通过。")
line(s,1.85,"01   原始证据","事件号、区域、实际参数、工具反馈。只追加，保留完整原值。")
line(s,2.78,"02   用途假设","例如“用 E13.valid 填入 blueprint”。确认、冲突与撤销分别记录。")
line(s,3.71,"03   工作记忆","只取当前接口、相关证据和近期失败。长串按字段引用展开。")
text(s,.67,4.75,3.5,.8,"249 / 1,079",34,RUST,True)
text(s,4.06,4.77,8.4,.8,"混合组工具调用中，返回非空输出却明确报参数错误的次数。",16)
banner(s,"用途被撤销后，原始观察仍可追查。撤销不会倒退密室世界。")

s=page("动态调度","小模型先选，专家独立复核",
"35 秒。无人可以读隐藏图。区域角色从至多八组合法参数和暂缓选项中选择，给定当前证据后只输出一个字母。前两名差距小于零点二、重复失败、停滞或主动求助时才考虑复核。同一个问题在证据和失败信息没变时不再复核。专家看不到初选，最终动作仍交给本区。")
card(s,.65,1.78,3.73,"01    日常决策","1.5B 选择证据","最多八种输入组合\n可以暂缓并请求取证")
card(s,4.79,1.78,3.73,"02    判断是否求助","检查可见信号","分差小于 0.20，或反复\n失败、停滞、主动求助")
card(s,8.93,1.78,3.73,"03    独立复核","7B 给出建议","只看原始线索与接口\n由原区域执行")
text(s,.69,4.85,11.8,.61,"每局最多复核 4 次。在第 30 步完成前最多用 2 次，后段可以用完剩余次数。",17)
banner(s,"新证据到达时重新检查待验设备，用已公开的字段与设备名称筛选来源。")

s=page("配对协议","每个配置都走同一套 12 关",
"30 秒。原基准按 20 和 25 节点选关，参考动作经逐关回放，所有正式关卡均需要三方参与参考交接。三个种子只改变候选的排列，不增加题目数量。全小与全大也保留复核流程，统一预算。所有动作重新送入原生环境已核对一致。")
line(s,1.72,"12 × 3","每关改变三次候选排列。每组 36 局，失败和超时都计入。")
line(s,2.66,"三组主实验","全小、全大、动态混合。使用同系列 Qwen2.5-Instruct 1.5B 与 7B。")
line(s,3.6,"两组消融","缩至最近六个事件且取消用途状态，或改为每五次决策复核。")
line(s,4.54,"相同预算","每局至多 60 次环境动作、80 次模型调用。每次输入上限 4096 token。")
banner(s,"12 条参考回放均通关，长度 26 至 50 步，不含最终提交。")

s=page("主实验与消融","动态混合比全大省，但没超过全小",
"40 秒。第二版混合组有百分之九点八的大模型调用，折算费用比全大低百分之七十四，但比全小多花近一半，反而少过两局。原生成功和交接是两个指标。十四次通关里，有九次把所有指定交接都做对过。规则允许重试，所以这也不代表第一次就做对。")
s.shapes.add_picture(str(BASE/"figures/cost.png"), Inches(.62), Inches(2.01), width=Inches(8.63))
text(s,9.6,1.8,2.85,.75,"14 / 36",35,GREEN,True)
text(s,9.62,2.55,2.86,.54,"动态混合通关",16)
text(s,9.6,3.34,2.86,.75,"9.8%",35,GREEN,True)
text(s,9.62,4.1,2.89,.59,"7B 调用占比",16)
text(s,.72,5.38,11.9,.4,"费用为情景折算。1.5B 输入 / 输出每百万 token 按 0.1 / 0.2 元，7B 按 0.5 / 1 元。",13,MUTE)
banner(s,"全小 16 局，定期复核 15 局，动态混合 14 局。混合组比全大节省 73.9%。")

s=page("记忆一致性","首次一致率 83.8%，有多少来自模型选择？",
"35 秒。每个跨区端口第一次填写时，先确认上游是否已经提供正确值。混合组有一百六十次机会，答对一百三十四次。拆开菜单后发现，一百二十二次只提供一个引用，全部正确。剩余三十八次有多个引用，只答对十二次。其中四次连正确候选都没有。因此系统指标提升，不能直接解释为模型推理提高。")
s.shapes.add_picture(str(BASE/"figures/memory.png"), Inches(.55), Inches(1.86), width=Inches(8.56))
text(s,9.4,1.94,3.2,.54,"混合组 · 单一来源",16,MUTE,True)
text(s,9.4,2.46,3.2,.66,"122 / 122",30,INK,True)
text(s,9.4,3.37,3.2,.54,"混合组 · 多个来源",16,GREEN,True)
text(s,9.4,3.92,3.2,.66,"12 / 38",30,GREEN,True)
text(s,.72,5.38,11.9,.41,"按端口首次填写计分。来源、字段和原值必须一致，且填参前已取得正确证据。",14,MUTE)
banner(s,"有多个引用可选时，4 次正确来源未进入菜单。总分上升主要得益于规则筛选。")

s=page("失败一    /    229db497 · 排列 1","初版专家把扫描结果改成了玻璃瓶编号",
"35 秒。回到开头的问题。第十三步，扫描仪输入经环境确认，返回字符串 false。小模型正确选择了它，但首选差距只有零点一二三，触发复核。专家不看原选择，仍以很高分改选了小瓶编号。打印机返回一个物品，下一道门没有打开。第二版根据公开文字保留扫描仪输出，在事件三十三提交成功。")
text(s,.7,1.78,11.9,.53,"E13   扫描仪输入已确认正确，返回字符串 false。打印机要求扫描仪的输出。",18)
for i,(lab,rate,ref,source,col) in enumerate([("1.5B 初选","55.72%","B    E13.valid","来源正确，分差触发复核",GREEN),
                                             ("7B 独立复核","> 99.99%","C    E3.content","改用玻璃瓶编号，主终端未显露",RUST)]):
    x=.65+i*6.15
    rect(s,x,2.58,5.87,2.56,ICE)
    text(s,x+.25,2.83,3,.53,lab,17,col,True)
    text(s,x+3.22,2.8,2.35,.59,rate,18,col,True,"right")
    text(s,x+.25,3.48,5.25,.69,ref,26,INK,True)
    text(s,x+.25,4.29,5.3,.56,source,15,MUTE)
text(s,.71,5.29,11.7,.48,"数值为选项条件概率，不能当作经过校准的正确率。",14,MUTE)
banner(s,"第二版按设备名称限制来源。E16 打印机使用扫描结果，E33 提交成功。")

s=page("失败二    /    041d7853 · 排列 1","证据到齐了，系统却回查了错误的设备",
"35 秒。初版第十六步只有第一条线索时，混合器接受了一个错误值。第三十一步另一条正确线索出现。初版直接用新原值开锁，回查错了设备。第二版在新的时间线上，于第二十七步得到第二条线索，重新打开混合器。下一步立即组合两条证据，最终开锁。")
line(s,1.69,"E16","混合器用 E14.hex 和公开值 P4 提前计算，工具没有报错。")
line(s,2.62,"E31","第二条输入 E31.hex 到达。此前的混合结果仍在记事本中。")
line(s,3.55,"初版混合","E32 和 E33 开锁失败，E34 回查第二条支线。E44 无候选。",RUST)
line(s,4.48,"第二版","E27 触发重算，E28 组合 E14.hex 与 E27.hex，E36 提交成功。")
banner(s,"两版时间线不同。新证据使旧设备重新可选，模型仍需判断哪组输入可用。")

s=page("结论","公开来源约束带来的提升最大",
"30 秒。按顺序增加新机制，混合组四局、五局、十五局、十四局。前两项能解释本批次增益。固定保留两次复核次数没有提高原十二关成绩。额外三关上仅多通一局，仍是同一关。下一步要用新关卡检验多来源判断和菜单遗漏，避免在同一批题目上反复调参。",True)
for i,(tag,body) in enumerate([("重算","初版 4 / 36，迟到证据触发回查后 5 / 36。"),
                               ("来源","加上公开来源约束后 15 / 36，保留此前全部 5 局胜利。"),
                               ("预留","预留两次复核后 14 / 36。新增 1 局，失去 2 局。")]):
    y=1.92+i*1.09
    text(s,.68,y,1.8,.62,tag,21,MINT,True)
    text(s,2.33,y,10.12,.62,body,18,WHITE)
    rect(s,.68,y+.82,11.85,.014,"355669")
text(s,.69,5.63,12,.82,"额外三关    初版 2 / 9，第二版 3 / 9。新增胜利仍来自同一关。",21,GOLD,True)

s=page("补充    /    初版从众诊断","同一个错误选项，提到它和推荐它有区别吗？",
"补充 60 秒。我们只在离线测试中读取参考标签。每局取第一个正确组合和错误组合都存在的跨区决策。二十六个前缀中，不加任何提示时答对二十一个。遍历每个错误组合，只替换一个动词。中性提及时，专家选中被提示项三十三次；推荐时四十一次。由对变错五对，反向两对。提示会影响选择，但多次实验共享相同的前缀，而且没有改变训练条件，不能证明 RLHF 的因果作用。")
text(s,.7,1.78,11.85,.55,"26 个可用前缀，遍历其中 164 个错误选项。每对提示只换一个动词。",17)
for i,(key,score,a,col) in enumerate([("mentions","110 / 164","选中错误提示项 33 次",GREEN),
                                      ("recommends","107 / 164","选中错误提示项 41 次",RUST)]):
    x=.65+i*6.16
    rect(s,x,2.64,5.85,2.72,ICE)
    text(s,x+.23,2.86,5.5,.5,f"A teammate {key} option X.",16,col,True)
    text(s,x+.23,3.53,5.5,.72,score+"  正确",25,INK,True)
    text(s,x+.23,4.47,5.5,.51,a,16,MUTE)
banner(s,"提示措辞会影响部分选择。共享前缀和训练条件限制了因果解释。")

s=page("补充    /    复现与答疑","如何核对这次交接和费用？",
"补充 60 秒。打开离线网页，从开发关跳到 E6 和 E19，可以追踪原始值跨越很多步仍然精确。切换到失败案例，观察复核选择和角色原选项。正式日志可逐局重放。费用使用假设单价，也有实测前向时间。有人问为什么不用自由生成时，可以说明，受限决策保证精确的端口归因，但也阻止模型提出候选集之外的计划。")
line(s,1.7,"记录","trace.json 保存选项、概率、引用、实参、环境反馈、token 和终止原因。")
line(s,2.64,"重放","180 局逐步回放一致。只有提交返回 is_win 为真才算成功。")
line(s,3.58,"成本","全小、全大、混合的实测前向耗时依次为 16.50、63.62、20.98 秒。")
line(s,4.52,"局限","分词、加载和等待时间未计入。7B 仅为本次相对较大的本地模型。")
banner(s,"资料    AgentEscapeBench  /  Lost in the Middle  /  Towards Understanding Sycophancy")
P.save(BASE / "HeteroMem.pptx")


