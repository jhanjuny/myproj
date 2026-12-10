"""Prevac HEAT3-PS(히터 전원장치) 읽기 전용 모니터 — 데모.

TMC13(QCM) 모니터와 같은 Prevac 프로토콜을 쓴다. 쓰기 주문은 구현하지 않았다.
  protocol  : 프레임 만들기/풀기 (읽기 주문만)
  transport : TCP(랜선) / 시리얼(RS232·RS485)
  client    : 장치 하나의 값 읽기
  simulator : 장비 없이 돌려 보는 가상 장치
"""
