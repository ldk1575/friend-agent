-- 크레딧 원장. 0001_init.sql 다음에 SQL Editor 에서 한 번 실행한다(staging 과 내 컴퓨터가 같은 시험용 프로젝트를 쓴다).
--
-- 크레딧이 늘고 준 기록을 한 줄씩 쌓기만 하고, 잔액은 그 사용자의 delta 합계다.
-- 잘못 쌓은 줄은 지우지 않고 되돌리는 줄을 새로 쌓는다. 내 데이터 전체 삭제(DELETE /api/data)도 이 표는 지우지 않는다.
-- ref 는 유일하다. 같은 가입 · 메시지 · 결제로 두 번 쌓으려 하면 데이터베이스가 거절한다.
-- RLS 를 켜고 정책은 만들지 않는다. 서버(secret key)만 읽고 쓴다.

create table if not exists public.credit_ledger (
  id bigint generated always as identity primary key,
  user_id uuid not null references auth.users (id) on delete cascade,
  delta integer not null check (delta <> 0),
  reason text not null,                    -- signup, chat, refund-chat, purchase
  ref text not null unique,                -- signup:<사용자> · chat:<uuid> · refund-chat:<uuid> · order:<주문 번호>
  created_at timestamptz not null default now()
);
create index if not exists credit_ledger_user_idx on public.credit_ledger (user_id, id);
alter table public.credit_ledger enable row level security;

-- 잔액 = 원장 합계
create or replace function public.credit_balance(p_user uuid)
returns integer
language sql stable
set search_path = public
as $$
  select coalesce(sum(delta), 0)::integer from public.credit_ledger where user_id = p_user;
$$;

-- 잔액 확인과 차감을 한 트랜잭션에서 한다. 같은 사용자의 요청 두 개가 동시에 와도
-- 사용자별 잠금(pg_advisory_xact_lock) 때문에 차례로 처리되어, 잔액 1 을 둘이 같이 통과하지 못한다.
-- 차감했으면 남은 잔액을, 모자라면 null 을 돌려준다.
create or replace function public.spend_credit(p_user uuid, p_amount integer, p_reason text, p_ref text)
returns integer
language plpgsql
set search_path = public
as $$
declare
  bal integer;
begin
  perform pg_advisory_xact_lock(hashtext('credit:' || p_user::text));
  select coalesce(sum(delta), 0) into bal from public.credit_ledger where user_id = p_user;
  if bal < p_amount then
    return null;
  end if;
  insert into public.credit_ledger (user_id, delta, reason, ref) values (p_user, -p_amount, p_reason, p_ref);
  return bal - p_amount;
end;
$$;

-- 함수는 기본으로 누구나(anon, authenticated) 부를 수 있다. 브라우저가 publishable key 로
-- 남의 크레딧을 빼지 못하게 서버 역할(service_role)만 부르게 한다.
revoke execute on function public.credit_balance(uuid) from public, anon, authenticated;
revoke execute on function public.spend_credit(uuid, integer, text, text) from public, anon, authenticated;
grant execute on function public.credit_balance(uuid) to service_role;
grant execute on function public.spend_credit(uuid, integer, text, text) to service_role;
