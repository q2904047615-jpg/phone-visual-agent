"""Offline whole-task regression: real canonical binder, no remote model or device."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from PIL import Image
from agent.application.qwen_visual_decision import QwenVisualDecisionObserver
from agent.application.universal_agent_orchestrator import UniversalAgentOrchestrator
from agent.domain.action_catalog import CANONICAL_ACTION_KINDS
from agent.domain.qwen_task_context import EFFECT_KINDS
from agent.domain.text_transport import TextTransportProfile
from agent.domain.ui_scene import UIScene, UIElement
from agent.domain.universal_action_controller import ResolvedSemanticAction
from agent.infrastructure.generic_action_adapter import GenericActionExecutionResult, GenericSingleActionAdapter
from agent.infrastructure import DeviceTaskRegistry, FileSystemAgentEvidenceStore
from agent.infrastructure.sqlite_session_repository import SqliteAgentSessionRepository
from test_ops_tools import reminder


def scene(number, *, text=None, focused=True, app='notes'):
    elements = () if text is None else (UIElement(element_id='local_audited_input_1', role='input',
        meaning='application_text_input', label='输入框', bounds=(.1,.6,.8,.8), confidence=1.,
        states={'input_field_id':'current_input','value':text,'focused':focused,
            'ime_preedit_text':'','input_multiline':True,'fully_visible':True,'enabled':True}, evidence=()),)
    return UIScene(app_id=app, screen_id=f'page_{number}', summary=f'当前第{number}页',
        elements=elements, stable=True, confidence=1., fingerprint=f'frame_{number}')


def decision(kind=None, *, meaning='open_details', role='button', text=None, outcome='matched',
    goal_status=None):
    """One gateway decision. ``outcome`` is the previous action's visual result.

    For a finish, ``postcondition`` is the model's verdict on the whole goal, not
    on the last action, so it defaults to confirmed; pass ``goal_status`` to
    model a finish whose CURRENT frame does not confirm the goal.
    """
    wire_kind = {
        'tap_semantic': 'tap', 'dismiss_overlay': 'dismiss',
        'swipe_element': 'swipe', 'input_verified_text': 'input',
        'clear_verified_text': 'clear_input',
    }.get(kind, kind)
    value = {
        'status': 'finish' if kind is None else 'action',
        'action': wire_kind,
        'reason': '当前新图与本次执行记录证明结果',
        'previous_action_outcome': outcome,
        'effect': meaning if meaning in EFFECT_KINDS else None,
        'point': [230, 670] if kind in {'tap_semantic', 'dismiss_overlay', 'double_tap', 'long_press'} else None,
        'direction': None, 'start': None, 'end': None,
        'text': text if kind == 'input_verified_text' else None,
        'app': None, 'wait_seconds': 300 if kind == 'wait_for_change' else None,
        'state_action_consistent': True,
        'postcondition': {'status': goal_status or ('confirmed' if kind is None else
            {'matched':'confirmed', 'unmatched':'not_confirmed', 'uncertain':'unknown'}[outcome]),
            'fact': '测试夹具动作后状态'},
    }
    return value


class Observation:
    def __init__(self, scene, device_id, observation_id='initial-observation', **_):
        self.scene, self.device_id, self.observation_id = scene, device_id, observation_id
        self.fingerprint = scene.fingerprint
    def get_candidate(self, key):
        return self.scene.get_element(key)
    def to_dict(self):
        return {'scene':self.scene.to_dict(),'device_id':self.device_id,
            'observation_id':self.observation_id,'fingerprint':self.fingerprint}


class Adapter:
    def __init__(self, rows):
        self.rows, self.position, self.calls, self.contexts = rows, 0, [], []
        self.frames = [Image.new('RGB',(100,200),'white') for _ in range(4)]
    def supported_action_kinds(self):
        return CANONICAL_ACTION_KINDS - {'launch_app'}
    def text_transport_profile(self):
        return TextTransportProfile(protocol_version='2026-09-02-adb-keyboard-v1',
            profile_id='offline-profile', device_id='device-1', adb_serial='offline-device', enabled=True,
            capabilities=('append_text','clear_text'), command_timeout_seconds=10)
    def capture_scene(self, goal, **_):
        self.contexts.append(goal.entities)
        current, payload = self.rows[self.position]
        return current, self.frames, tuple(f'frame_{i}' for i in range(4)), payload
    def execute(self, *, requested_action, planned_scene, goal, action_authority, **_):
        self.calls.append(requested_action)
        resolved = ResolvedSemanticAction(node_id=requested_action.node_id, kind=requested_action.action,
            **{k:v for k,v in requested_action.params.items() if k in {'text','text_transport','input_fragment',
                'input_field_id','prior_input_value','expected_input_value'}})
        physical_actions = 0 if requested_action.action == 'wait_for_change' else 1
        post_goal = GenericSingleActionAdapter._post_action_goal(goal, authority=action_authority, requested=requested_action,
            resolved=resolved, physical_actions=physical_actions)
        self.contexts.append(post_goal.entities)
        self.position += 1
        after, payload = self.rows[self.position]
        return GenericActionExecutionResult(requested_action=requested_action, rebound_action=requested_action,
            resolved_action=resolved,before_scene=planned_scene,after_scene=after,
            planned_scene_fingerprint=planned_scene.fingerprint,confirmation_frame_identity_verified=True,
            confirmation_frame_delta=0.,physical_actions=physical_actions,robot_result=True,evidence=(),
            after_model_decision=payload,after_frames=tuple(self.frames),
            after_frame_paths=tuple(f'after_{self.position}_{i}' for i in range(4)))


class LoopHarness(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
    def start(self, rows, goal='打开笔记，清空输入框，然后回主屏幕', **kwargs):
        adapter = kwargs.pop('adapter', None) or Adapter(rows)
        observer = kwargs.pop('observer', None) or QwenVisualDecisionObserver(SimpleNamespace(status=lambda:{'model':'offline'}),
            trusted_observation_frame_validator=lambda *_a,**_k:None)
        registry = DeviceTaskRegistry(lease_directory=Path(self.temp.name)/'leases')
        self.addCleanup(lambda: registry.release('device-1','session-1'))
        loop = UniversalAgentOrchestrator(required_action_kind=kwargs.pop('required_action_kind', ''),
            model_gateway=observer, adapter_factory=lambda _:adapter,
            evidence_store_factory=FileSystemAgentEvidenceStore, trusted_observation_factory=Observation,
            device_registry=registry)
        session = loop.start(session_id='session-1',raw_goal=goal,device_id='device-1',
            run_dir=Path(self.temp.name)/'run',**kwargs)
        return loop,session,adapter
    def run_saying_yes(self, loop, session):
        """Run the task; the user agrees whenever it stops to ask. Returns what it asked about."""
        asked=[]
        loop.run_autonomous_safe_loop(session)
        while session.status=='awaiting_effect_confirmation':
            scope=session.effect_confirmation_authority.scope()
            asked+=scope['effect_ids']
            loop.approve_effects(session,scope)
            if session.status in ('awaiting_confirmation','needs_reobservation'):  # not when paused meanwhile
                loop.run_autonomous_safe_loop(session)
        return asked


class WholeTaskLoopTests(LoopHarness):
    def test_navigation_clear_home_is_one_task(self):
        rows=[(scene(0),decision('tap_semantic')),(scene(1,text='旧内容'),decision('clear_verified_text')),
            (scene(2,text='',focused=None),decision('home')),(scene(3,app='launcher'),decision())]
        loop,s,a=self.start(rows)
        loop.run_autonomous_safe_loop(s)
        self.assertEqual(s.status,'succeeded')
        self.assertEqual([x.action for x in a.calls],['tap_semantic','clear_verified_text','home'])
        self.assertEqual([len(x['history']) for x in a.contexts],[0,1,2,3])
        self.assertNotIn('task_graph',s.snapshot())
    def test_input_send_home_variation(self):
        text='aaazjie？你好\n  保留空格 '
        rows=[(scene(0,text=''),decision('input_verified_text',text=text)),
            (scene(1,text=text),decision('tap_semantic',meaning='send_message')),
            (scene(2,text=''),decision('home')),(scene(3,app='launcher'),decision())]
        loop,s,a=self.start(rows,goal='将指定内容发给目标联系人，然后返回桌面',exact_input_text=text)
        self.assertEqual(['send_message'],self.run_saying_yes(loop,s))
        self.assertEqual(s.status,'succeeded')
        self.assertEqual(a.calls[0].params['input_fragment'],text)
        # The confirm dialog reads the typed text from here.
        typed=s.snapshot()['history'][0]['qwen_decision']['next_action']
        self.assertEqual(('input_verified_text',text),(typed['action'],typed['params']['text']))
        self.assertEqual(s.physical_actions,3)
    def test_uncertain_effect_stops_before_repeated_send(self):
        rows=[(scene(0),decision('tap_semantic',meaning='send_message')),
            (scene(1),decision('tap_semantic',meaning='send_message',outcome='uncertain'))]
        loop,s,a=self.start(rows,goal='发送一条消息')
        self.assertEqual(['send_message'],self.run_saying_yes(loop,s))
        self.assertEqual(s.status,'paused')
        self.assertIn('不确定',s.auto_pause_reason)
        self.assertEqual(len(a.calls),1)
    def test_uncertain_effect_can_wait_for_delayed_visual_confirmation(self):
        rows=[(scene(0),decision('tap_semantic',meaning='send_message')),
            (scene(1),decision('wait_for_change',outcome='uncertain')),
            (scene(2),decision(outcome='matched'))]
        loop,s,a=self.start(rows,goal='发送一条消息')
        self.assertEqual(['send_message'],self.run_saying_yes(loop,s))
        self.assertEqual(s.status,'succeeded')
        self.assertEqual(['tap_semantic','wait_for_change'],[x.action for x in a.calls])
        self.assertEqual(1,s.physical_actions)

    def test_uncertain_effect_can_navigate_without_repeating_effect(self):
        rows=[(scene(0),decision('tap_semantic',meaning='send_message')),
            (scene(1),decision('back',outcome='uncertain')),
            (scene(2),decision(outcome='matched'))]
        loop,s,a=self.start(rows,goal='发送一条消息')
        self.assertEqual(['send_message'],self.run_saying_yes(loop,s))
        self.assertEqual(s.status,'succeeded')
        self.assertEqual(['tap_semantic','back'],[x.action for x in a.calls])
        self.assertEqual(2,s.physical_actions)

    def test_unknown_focus_cannot_type(self):
        with self.assertRaisesRegex(Exception,'聚焦'):
            self.start([(scene(0,text='',focused=None),decision('input_verified_text',text='正文'))])
    def test_body_must_match_explicit_api_text(self):
        with self.assertRaisesRegex(Exception,'逐字正文'):
            self.start([(scene(0,text=''),decision('input_verified_text',text='篡改'))],exact_input_text='原文')
    def test_stale_scope_not_executed(self):
        loop,s,a=self.start([(scene(0),decision('home')),(scene(1),decision())])
        scope=s.confirmation_authority.scope()
        scope['fingerprint']='old-frame'
        with self.assertRaisesRegex(Exception,'scope'):
            loop.confirm_one(s,scope)
        self.assertEqual(a.calls,[])
    def test_authentication_waits_for_exact_action_confirmation(self):
        loop,s,a=self.start([(scene(0),decision('tap_semantic',meaning='authentication')),
            (scene(1),decision())],goal='登录账号')
        self.assertEqual(s.status,'awaiting_effect_confirmation')
        loop.run_autonomous_safe_loop(s)
        self.assertEqual(a.calls,[])
        loop.approve_effects(s,s.effect_confirmation_authority.scope())
        self.assertEqual(s.status,'succeeded')
        self.assertEqual(len(a.calls),1)

    def test_publish_and_send_wait_for_the_user_every_time(self):
        for effect in ('publish_content','send_message'):
            with self.subTest(effect=effect):
                loop,s,a=self.start([(scene(0),decision('home')),
                    (scene(1),decision('tap_semantic',meaning=effect)),
                    (scene(2),decision('back')),
                    (scene(3),decision('tap_semantic',meaning=effect)),
                    (scene(4),decision())],goal='发出两条内容')
                loop.run_autonomous_safe_loop(s)
                self.assertEqual('awaiting_effect_confirmation',s.status)
                self.assertIn('等待用户确认',s.auto_pause_reason)
                self.assertEqual(['home'],[x.action for x in a.calls])
                # Running the task again does not count as a yes.
                loop.run_autonomous_safe_loop(s)
                self.assertEqual(['home'],[x.action for x in a.calls])
                # One yes covers one tap: the second one asks again.
                first=s.effect_confirmation_authority.scope()
                loop.approve_effects(s,first)
                loop.run_autonomous_safe_loop(s)
                self.assertEqual('awaiting_effect_confirmation',s.status)
                self.assertEqual(['home','tap_semantic','back'],[x.action for x in a.calls])
                self.assertNotEqual(first,s.effect_confirmation_authority.scope())
                loop.approve_effects(s,s.effect_confirmation_authority.scope())
                self.assertEqual('succeeded',s.status)
                self.assertEqual(4,s.physical_actions)

    def test_a_second_yes_from_another_window_does_not_end_the_task(self):
        loop,s,a=self.start([(scene(0),decision('tap_semantic',meaning='publish_content')),
            (scene(1),decision('back')),(scene(2),decision())],goal='发一篇笔记')
        scope=s.effect_confirmation_authority.scope()
        loop.approve_effects(s,scope)
        with self.assertRaisesRegex(RuntimeError,'已经在别的窗口确认过了'):
            loop.approve_effects(s,scope)
        self.assertEqual('awaiting_confirmation',s.status)
        loop.run_autonomous_safe_loop(s)
        self.assertEqual('succeeded',s.status)
        self.assertEqual(['tap_semantic','back'],[x.action for x in a.calls])

    def test_the_reminder_reads_a_waiting_task_from_the_real_task_database(self):
        folder=Path(self.temp.name)/'runtime'
        sessions=SqliteAgentSessionRepository(folder/'runtime.sqlite3')
        self.addCleanup(sessions.close)
        loop,s,_a=self.start([(scene(0),decision('home')),
            (scene(1),decision('tap_semantic',meaning='publish_content')),
            (scene(2),decision('tap_semantic',meaning='send_message')),(scene(3),decision())],goal='发一篇笔记并回复评论')
        sessions.add(s)
        self.assertEqual({},reminder.waiting_questions(folder))
        asked=[]
        loop.run_autonomous_safe_loop(s)
        while s.status=='awaiting_effect_confirmation':
            sessions.save(s)
            (key,question),=reminder.waiting_questions(folder).items()
            asked.append((key,question['reason'],question['effects'],question['goal']))
            loop.approve_effects(s,s.effect_confirmation_authority.scope())
        sessions.save(s)
        self.assertEqual([('下一步会发布内容，需要用户先确认。',['publish_content'],'发一篇笔记并回复评论'),
            ('下一步会发送消息或评论，需要用户先确认。',['send_message'],'发一篇笔记并回复评论')],[x[1:] for x in asked])
        self.assertNotEqual(asked[0][0],asked[1][0])
        self.assertEqual({},reminder.waiting_questions(folder))

    def test_effect_approval_can_be_consumed_without_executing_action(self):
        loop,s,a=self.start([(scene(0),decision('tap_semantic',meaning='authentication')),
            (scene(1),decision())],goal='登录账号')
        self.assertEqual(s.status,'awaiting_effect_confirmation')
        loop.approve_effects_without_execution(s,s.effect_confirmation_authority.scope())
        self.assertEqual(s.status,'awaiting_confirmation')
        self.assertEqual(s.physical_actions,0)
        self.assertEqual(a.calls,[])
        loop.confirm_one(s,s.confirmation_authority.scope())
        self.assertEqual(s.physical_actions,1)
        self.assertEqual(len(a.calls),1)
    def test_observation_budget_pause_does_not_succeed(self):
        loop,s,a=self.start([(scene(0),decision('home'))],max_observations=1)
        loop.run_autonomous_safe_loop(s)
        self.assertEqual(s.status,'budget_paused')
        self.assertEqual(a.calls,[])

if __name__ == '__main__':
    unittest.main()


