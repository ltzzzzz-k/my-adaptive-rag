from src.config import settings
from src.ingest import ingest_file


def build_realistic_kb():
    """构建包含 30+ 个高相似干扰块的企业级测试知识库"""
    doc_dir = settings.DATA_DIR / "sample_docs"
    doc_dir.mkdir(parents=True, exist_ok=True)

    # 1. 先保留并重新入库我们的核心手册（覆盖重建）
    core_file = doc_dir / "company_policy.md"
    ingest_file(core_file, overwrite=True)

    # 2. 生成一份包含大量高度相似产品代号、端口、分机号和相近制度的干扰文档（追加进 FAISS）
    distractor_file = doc_dir / "enterprise_archive.md"
    lines = ["# 星辰科技历年系统清单与各部门补充制度\n"]

    # 制造 12 个极其相似的数据同步服务型号（故意避开 X7，不与真相冲突）
    for i in [1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13]:
        lines.append(
            f"## 内部数据同步服务 SyncCore-X{i}\n"
            f"数据同步服务内部代号为 SyncCore-X{i}，主要负责第 {i} 业务区的数据同步，"
            f"负责人是基础架构组工程师陈工{i}号，故障应急热线分机号为 {4080 + i}，默认监控端口 {8800 + i}。\n"
        )

    # 制造 8 个极其相似的大模型网关历史/分支版本（避开 V2）
    for v in [1, 3, 4, 5, 6, 7, 8, 9]:
        lines.append(
            f"## 内部网关版本 Project-Nebula-V{v}\n"
            f"公司自研大模型网关分支代号为 Project-Nebula-V{v}，用于灰度测试集群 {v}，"
            f"默认服务端口为 {8910 + v}，运维值班分机号 {4100 + v}。\n"
        )

    # 制造相近但不同的财务与差旅补充制度（不与现行国内标准冲突）
    lines.append("""
## 海外出差住宿与补贴补充规定
员工赴欧美及日韩等海外地区出差时，住宿标准按每晚不超过 180 美元执行，海外餐饮补贴每天固定 50 美元，需在归国后 30 个工作日内走国际财务通道报销。

## 实习生入职与交通补贴制度
暑期及日常实习生享有每月 300 元通勤交通补贴，加班超过晚上 21:00 可凭打车电子发票实报实销，报销需在次月 5 个工作日内提交。

## 毛 GMV 与预估 GMV 口径说明
市场部周报使用的「毛 GMV」指所有已下单订单金额总和（含未支付及后续退款订单）；运营部使用的「预估 GMV」包含购物车待结算转化预测值，仅作趋势参考，不可用于财务核算。

## 硬件设备采购审批规范
研发部门采购单价超过 5000 元的测试服务器或显卡设备，需提前提交 IT 资产申请单，由技术总监与采购部双审批通过后方可下单。
""")

    with open(distractor_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    ingest_file(distractor_file, overwrite=False)


if __name__ == "__main__":
    build_realistic_kb()