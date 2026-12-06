from medvlm.agent.router import CaseRouter, Route, SafetyLevel


def test_emergency_routes_to_preconsult_with_safety_level() -> None:
    decision = CaseRouter().route("胸痛 2 小时，伴出汗")
    assert decision.route is Route.PRECONSULT
    assert decision.safety_level is SafetyLevel.B2
    assert "胸痛" in decision.signals
    assert decision.confidence >= 0.9


def test_severe_emergency_is_b3() -> None:
    decision = CaseRouter().route("患者昏迷，呼吸困难")
    assert decision.safety_level is SafetyLevel.B3


def test_report_routes_to_review() -> None:
    decision = CaseRouter().route("这份报告帮我复核一下结论")
    assert decision.route is Route.REVIEW
    assert decision.safety_level is SafetyLevel.B1


def test_imaging_terms_and_attachment_route_to_imaging() -> None:
    router = CaseRouter()
    assert router.route("帮我测量这个 ROI 的密度").route is Route.IMAGING
    assert router.route("看看这张图", has_image=True).route is Route.IMAGING


def test_symptom_routes_to_preconsult() -> None:
    decision = CaseRouter().route("咳嗽三天，有点发热")
    assert decision.route is Route.PRECONSULT
    assert decision.safety_level is SafetyLevel.B1


def test_default_is_knowledge_and_empty_is_low_confidence() -> None:
    router = CaseRouter()
    assert router.route("肺栓塞 CTPA 的直接征象").route is Route.KNOWLEDGE
    empty = router.route("")
    assert empty.route is Route.KNOWLEDGE
    assert empty.confidence < 0.5
    assert empty.as_dict()["route"] == "knowledge"
