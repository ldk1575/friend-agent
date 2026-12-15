-- 결제 주문. 0002_credits.sql 다음에 SQL Editor 에서 한 번 실행한다.
--
-- 주문은 화면이 보낸 상품 ID 로 서버가 상품표에서 금액과 크레딧을 찾아 '대기'로 만든다.
-- 승인 API 가 성공하면 complete_order 가 주문을 '완료'로 바꾸고 원장에 order:<주문 번호> + 줄을 쌓는다(한 트랜잭션).
-- RLS 를 켜고 정책은 만들지 않는다. 서버(secret key)만 읽고 쓴다.

create table if not exists public.orders (
  id bigint generated always as identity primary key,
  order_id text not null unique,             -- 추측할 수 없는 무작위 값(토스페이먼츠 규칙: 6~64자, 영문 · 숫자 · - _ =)
  user_id uuid not null references auth.users (id) on delete cascade,
  product_id text not null,
  amount integer not null check (amount > 0),
  credits integer not null check (credits > 0),
  status text not null default 'pending' check (status in ('pending', 'done', 'failed')),
  idempotency_key text not null,             -- 승인 API 의 Idempotency-Key. 같은 주문은 항상 같은 값
  payment_key text,
  approved_at timestamptz,
  failure_code text,
  created_at timestamptz not null default now()
);
create index if not exists orders_user_idx on public.orders (user_id, id);
alter table public.orders enable row level security;

-- 대기 중인 주문만 완료로 바꾸고, 바꾼 경우에만 원장에 + 줄을 쌓는다.
-- 같은 승인 요청이 거의 동시에 두 번 와도 update 의 status 조건 때문에 한쪽만 true 를 받는다.
-- 원장의 ref 가 유일하므로 + 줄은 어떤 경우에도 하나뿐이다.
create or replace function public.complete_order(p_order_id text, p_payment_key text, p_approved_at timestamptz)
returns boolean
language plpgsql
set search_path = public
as $$
declare
  o public.orders;
begin
  update public.orders
     set status = 'done', payment_key = p_payment_key, approved_at = p_approved_at
   where order_id = p_order_id and status = 'pending'
  returning * into o;
  if not found then
    return false;
  end if;
  insert into public.credit_ledger (user_id, delta, reason, ref)
  values (o.user_id, o.credits, 'purchase', 'order:' || o.order_id)
  on conflict (ref) do nothing;
  return true;
end;
$$;

revoke execute on function public.complete_order(text, text, timestamptz) from public, anon, authenticated;
grant execute on function public.complete_order(text, text, timestamptz) to service_role;
