# IM聚宽策略任务

## 聚宽代码基础框架

必须包含initialize、before_market_open、market_open、after_market_close函数，代码中其他的类、方法、属性、变量均不做限制。

```python
# 导入函数库
from jqdata import *

## 初始化函数，设定基准等等
def initialize(context):
    # 设定沪深300作为基准
    set_benchmark('000300.XSHG')
    # 开启动态复权模式(真实价格)
    set_option('use_real_price', True)
    # 输出内容到日志 log.info()
    log.info('初始函数开始运行且全局只运行一次')
    ### 期货相关设定 ###
    # 设定账户为金融账户
    set_subportfolios([SubPortfolioConfig(cash=context.portfolio.starting_cash, type='index_futures')])
    # 期货类每笔交易时的手续费是：买入时万分之0.23,卖出时万分之0.23,平今仓为万分之23
    set_order_cost(OrderCost(open_commission=0.000023, close_commission=0.000023,close_today_commission=0.000023), type='index_futures')
    # 设定保证金比例
    set_option('futures_margin_rate', 0.15)

    # 设置期货交易的滑点
    set_slippage(StepRelatedSlippage(2))
    # 运行函数（reference_security为运行时间的参考标的；传入的标的只做种类区分，因此传入'IF8888.CCFX'或'IH1602.CCFX'是一样的）
    # 注意：before_open/open/close/after_close等相对时间不可用于有夜盘的交易品种，有夜盘的交易品种请指定绝对时间（如9：30）
      # 开盘前运行
    run_daily( before_market_open, time='09:00', reference_security='IF8888.CCFX')
      # 开盘时运行
    run_daily( market_open, time='09:30', reference_security='IF8888.CCFX')
      # 收盘后运行
    run_daily( after_market_close, time='15:30', reference_security='IF8888.CCFX')


## 开盘前运行函数

def before_market_open(context):
    # 输出运行时间
    log.info('函数运行时间(before_market_open)：'+str(context.current_dt.time()))

## 开盘时运行函数

def market_open(context):
    log.info('函数运行时间(market_open):'+str(context.current_dt.time()))

## 收盘后运行函数

def after_market_close(context):
    log.info(str('函数运行时间(after_market_close):'+str(context.current_dt.time())))
```


## 函数说明

- initialize：策略中必须包含的初始化函数，其中设定策略相关的一些参数，如参考基准、复权模式、账户类型、账户费率、保证金比例和滑点
- before_market_open：开盘前函数，进行一些数据准备，主力合约更换等操作
- market_open：开盘时运行的函数，主要执行盘中任务，每一个Bar需执行的逻辑，进行数据计算、委托、交易等操作
- after_market_close：收盘后函数，主要进行当日操作的总结，变量的更新等


## 聚宽平台的api和相关教程

- 聚宽平台的api：https://www.joinquant.com/help/api/help#name:api
- 聚宽常见问题：https://www.joinquant.com/help/api/help#faq:如何编写一个最简单的策略？
- 数据获取函数教程：https://www.joinquant.com/view/community/detail/5e4d0eac18d9ddb774452a7eb8f58bd4（认真学习和参考）
- 关于下单函数的说明：https://www.joinquant.com/view/community/detail/3c7c9e987e011d531cf81222c83f7925（认真学习和参考，尤其注意市价单的设定方式，以及方向的设定）


## 关于策略生成方面：

1. 是否日内平仓：是，14:55若有仓位则需平仓
2. 参赛标的：IM
3. 比赛策略：参赛者每期需要提交2个策略，包括IM-趋势多，IM-趋势空
4. 策略的一组信号由一开一平两个信号组成，且开平均只能为1手
5. 策略不允许出现双向开仓情况，及多策略中仅能开多单，空策略中仅能开空单
6. 初始资金标准：50万
7. 无效策略范围：日均信号小于1组及超过6组的；
8. 要求是趋势策略，即盈亏比大
9. 要求标的为中证1000股指期货，每日交易期货的当月合约，只有在交割日当天交易下月合约

