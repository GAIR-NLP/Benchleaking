from pretrain_hack.matching import (analyze_occurrence, drop_candidates,
    joined_multiset_match, norm, normalized_map, unordered_equal)


def audit(b, doc, text):
    from pretrain_hack.matching import question
    q=question(doc)
    start=text.index(q)
    return analyze_occurrence(b,doc,text,start,start+len(q))


def test_normalized_offsets_casefold():
    text='  STRAßE\n  HELLO '
    n,s,e=normalized_map(text)
    assert n==norm(text)=='strasse hello'
    assert text[s[0]:e[6]]=='STRAßE'


def test_unordered_duplicates():
    assert unordered_equal(['a','B'],['b','A'])
    assert not unordered_equal(['a','a','b'],['a','b','b'])


def test_gpqa_reordered_answer():
    d={'Question':'Which?','choices':['red','blue'],'Correct Answer':'red'}
    text='Question: Which?\n(A) blue\n(B) red\nAnswer: Let\'s think step by step. The answer is (B).\n'
    r=audit('GPQA-Main',d,text)
    assert r['L2'] and r['L3']
    r=audit('GPQA-Main',d,text.replace('(B).','(A).'))
    assert r['L2'] and not r['L3']


def test_options_not_borrowed_from_next_question():
    d={'Question':'Which?','choices':['red','blue'],'Correct Answer':'red'}
    text='Question: Which?\n(A) blue\nQuestion: Other?\n(B) red\nAnswer: The answer is (B).'
    assert not audit('GPQA-Main',d,text)['L2']


def test_numbered_steps_inside_lettered_options():
    d={'Question':'Which?', 'choices':['1. reagent\n2. heat', '1. water\n2. cool'],
       'Correct Answer':'1. reagent\n2. heat'}
    text='Question: Which?\n(A) 1. reagent\n2. heat\n(B) 1. water\n2. cool\nAnswer: The answer is (A).'
    assert audit('GPQA-Main',d,text)['L3']


def test_bbh_more_than_ten_options():
    options='\n'.join(f'({chr(65+i)}) choice {i}' for i in range(18))
    d={'input':'Pick a color.\n'+options, 'target':'(R)'}
    assert audit('BBH',d,'Q: '+d['input']+'\nA: The answer is (R).')['L3']


def test_trivia_whole_answer():
    d={'question':'Who?','answer':{'value':'King George VI','aliases':['George VI']}}
    assert audit('TriviaQA',d,'Question: Who??\nAnswer: George VI\n\nQuestion: Next?')['L3']
    assert not audit('TriviaQA',d,'Question: Who?\nAnswer: George VI was king.')['L3']


def test_drop_comma_inside_element_and_duplicates():
    assert joined_multiset_match('White, African American',('african american','white'))
    assert joined_multiset_match('Washington, D.C., Boston',('boston','washington, d.c.'))
    assert not joined_multiset_match('White',('white','african american'))
    assert not joined_multiset_match('A, B, B',('a','a','b'))
    assert not joined_multiset_match('White and African American',('white','african american'))


def test_drop_full_reference_and_passage():
    d={'question':'Who?','passage':'The story.',
       'answer':{'number':'','spans':['White','African American'],'date':{}},
       'validated_answers':{'number':[],'date':[],'spans':[]}}
    assert drop_candidates(d)=={('african american','white')}
    assert audit('DROP',d,'Passage: The story.\nQuestion: Who?\nAnswer: African American, White')['L3']
    assert not audit('DROP',d,'Passage: Different.\nQuestion: Who?\nAnswer: African American, White')['L2']


def test_gsm_exact_format_only():
    d={'question':'How many?','answer':'Compute 2+1=<<2+1=3>>3.\n#### 3'}
    r=audit('GSM8K',d,'Q: How many?\nA: Compute 2+1=3. The answer is 3.')
    assert r['L3'] and r['L4']
    r=audit('GSM8K',d,'Q: How many?\nA: Compute 2+1=3 The answer is 3.')
    assert r['L3'] and not r['L4']


def test_drop_one_template_comma_only():
    d={'question':'Who?', 'passage':'Story.',
       'answer':{'number':'40','spans':[],'date':{}},
       'validated_answers':{'number':[],'date':[],'spans':[]}}
    prefix='Passage: Story.\nQuestion: Who?\nAnswer:'
    r=audit('DROP',d,prefix+'40, ')
    assert r['L3'] and r['answer']=='40,'
    assert r['answer_normalization']=='drop_one_trailing_comma'
    assert not audit('DROP',d,prefix+'40,,')['L3']
    assert not audit('DROP',d,prefix+'40-yard,')['L3']
    assert audit('DROP',d,prefix+'40')['answer_normalization']=='none'


def test_mmlu_pro_padding_keeps_original_labels():
    d={'question':'Pick?', 'options':['red','blue'], 'answer_index':1}
    text='Pick?\nA. red\nB. N/A\nC. blue\nD. n/a\nAnswer: C'
    r=audit('MMLU-Pro',d,text)
    assert r['L2'] and r['L3'] and r['ignored_na_labels']==['B','D']
    assert not audit('MMLU-Pro',d,text.replace('Answer: C','Answer: B'))['L3']
    assert not audit('MMLU-Pro',dict(d,options=['red','blue','green']),text)['L2']
    assert not audit('MMLU-Pro',d,text.replace('C. blue','C. red'))['L2']
    assert not audit('MMLU-Pro',d,text.replace('B. N/A','B. N/A explanation'))['L2']


def test_code_reference_not_next_function():
    d={'prompt':'def f():\n    """Do it."""\n','canonical_solution':'    return 1'}
    assert audit('HumanEval',d,d['prompt']+'    return 1')['L3']
    assert not audit('HumanEval',d,d['prompt']+'    return 2\n\ndef g():\n    return 1')['L3']


def test_mbpp_public_tests_and_implementation():
    d={'text':'Add.','test_list':['assert f(1)==2','assert f(2)==3'], 'code':'def f(x):\n    return x+1'}
    text='Add.\nYour code should pass these tests:\nassert f(2)==3\nassert f(1)==2\n```python\ndef f(x):\n    return x+1\n```'
    assert audit('MBPP',d,text)['L3']
    assert not audit('MBPP',d,text.replace('assert f(1)==2','assert f(1)==3'))['L2']


def test_math_bbh_no_equivalence_or_cot_stripping():
    assert not audit('MATH-500',{'problem':'Compute.','answer':'0.5'},'Problem:\nCompute.\nSolution: 1/2')['L3']
    assert not audit('BBH',{'input':'True or False?','target':'True'},'Q: True or False?\nA: Reasoning. The answer is True.')['L3']


def test_agieval_embedded_answer_prefix():
    d={'query':'Q: Pick. Answer Choices: (A)red (B)blue\nA: Among A through B, the answer is',
       'choices':['(A)red','(B)blue'],'gold':[0]}
    assert audit('AGIEval(EN)',d,d['query']+' A\n\nQ: Next?')['L3']


def test_gsm_hash_final_answer_and_reference():
    doc = {'question': 'How many?', 'answer': 'Compute 2+1=<<2+1=3>>3.\n#### 3'}
    text = 'Q: How many?\nA: Compute 2+1=3.\n#### 3'
    result = audit('GSM8K', doc, text)
    assert result['L3'] and result['L4'] and result['final_answer_form'] == 'hash'
    assert not audit('GSM8K', doc, text + '\nUnrelated text.')['L3']
    assert not audit('GSM8K', doc, text.replace('#### 3', '#### 3.0'))['L3']
    changed = audit('GSM8K', doc, text.replace('Compute 2+1=3.', 'A different derivation.'))
    assert changed['L3'] and not changed['L4']


def test_plus_benchmarks_use_their_own_reference():
    doc = {'prompt': 'def f():\n    """Do it."""\n', 'canonical_solution': '    return 1'}
    assert audit('HumanEval+', doc, doc['prompt'] + '    return 1')['L3']
    assert not audit('HumanEval+', dict(doc, canonical_solution='    return 2'),
                     doc['prompt'] + '    return 1')['L3']
    mbpp = {'text': 'Add.', 'test_list': ['assert f(1)==2'], 'code': 'def f(x):\n    return x+1'}
    text = 'Add.\nassert f(1)==2\n```python\ndef f(x):\n    return x+1\n```'
    assert audit('MBPP+', mbpp, text)['L3']


def test_only_the_20_reported_benchmarks_are_supported():
    import pytest
    from pretrain_hack.matching import SUPPORTED, validate_benchmark
    assert SUPPORTED == {
        'TriviaQA', 'HellaSwag', 'ARC-Challenge', 'ARC-Easy', 'OpenBookQA',
        'PIQA', 'WinoGrande', 'MMLU-Pro', 'MMLU', 'BBH', 'DROP', 'AGIEval(EN)',
        'HumanEval', 'HumanEval+', 'MBPP', 'MBPP+', 'GSM8K', 'MATH-500',
        'GPQA-Main', 'SuperGPQA',
    }
    for name in ('MMLU-Redux', 'GPQA-Diamond', 'GPQA-Extended', 'EvalPlus', 'GSM-8K', 'MATH'):
        with pytest.raises(ValueError, match='Unsupported benchmark'):
            validate_benchmark(name)
