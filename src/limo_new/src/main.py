#!/usr/bin/env python
# -*- coding: utf-8 -*-
import rospy
from limo_new.orchestrator import MultiPointNavigation

def main():
    try:
        navigator = MultiPointNavigation()
        navigator.run()
    except rospy.ROSInterruptException:
        rospy.loginfo("多点导航节点被中断")
    except Exception as e:
        rospy.logerr("发生错误: %s", str(e))
        import traceback
        rospy.logerr(traceback.format_exc())

if __name__ == '__main__':
    main()
